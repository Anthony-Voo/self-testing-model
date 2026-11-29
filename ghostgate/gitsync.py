"""Auto-backup of training state to a GitHub branch, and restore from it.

Checkpoints go to a separate branch (default `checkpoints`) as a single commit that is
force-pushed each time, so the repo does not grow by ~20 MB per backup. Your code branch
(`main`) is never touched. Any machine started with --git-sync (your PC, Colab, a cloud
session) first pulls that branch if it is further along than its local files, so training
continues wherever it last stopped.

Safety: a machine will not overwrite the branch if another machine has pushed a state that
is further along. Run only one trainer at a time per run directory.
"""
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
import uuid

FILES = ("best.pt", "latest.pt", "log.jsonl")


class GitSync:
    def __init__(self, run_dir, log, remote="origin", branch="checkpoints", every_min=30.0):
        self.run_dir, self.log, self.remote, self.branch = run_dir, log, remote, branch
        self.every = every_min * 60
        self.root = self._git("rev-parse", "--show-toplevel", cwd=run_dir).decode().strip()
        self.rel = os.path.relpath(os.path.abspath(run_dir), self.root).replace(os.sep, "/")
        self.run_id = uuid.uuid4().hex[:8]
        self._last = 0.0
        self._last_it = None
        self._thread = None

    # ------------------------------------------------------------------ git helpers
    def _git(self, *args, env=None, cwd=None):
        r = subprocess.run(["git", *args], cwd=cwd or self.root, env=env, capture_output=True)
        if r.returncode:
            raise RuntimeError(f"git {args[0]} failed: {r.stderr.decode(errors='replace').strip()[:300]}")
        return r.stdout

    def _fetch_state(self):
        """Fetch the backup branch; return its state.json dict, or None if there is no backup yet."""
        try:
            self._git("fetch", "-q", "--depth=1", self.remote, self.branch)
            return json.loads(self._git("show", f"FETCH_HEAD:{self.rel}/state.json"))
        except (RuntimeError, ValueError):
            return None

    # ------------------------------------------------------------------ restore
    def restore_if_newer(self, local_it):
        state = self._fetch_state()
        if not state or state.get("it", -1) <= local_it:
            return None
        for name in FILES:
            try:
                data = self._git("show", f"FETCH_HEAD:{self.rel}/{name}")
            except RuntimeError:
                continue
            path = os.path.join(self.run_dir, name)
            with open(path + ".tmp", "wb") as f:
                f.write(data)
            os.replace(path + ".tmp", path)
        return state

    # ------------------------------------------------------------------ backup
    def maybe_push(self, it, level, force=False):
        """Back up in a background thread if --sync-every-min has passed (or force)."""
        if self._thread and self._thread.is_alive():
            if not force:
                return
            self._thread.join()
        if it == self._last_it or (not force and time.time() - self._last < self.every):
            return
        self._last, self._last_it = time.time(), it
        self._thread = threading.Thread(target=self._push, args=(it, level))
        self._thread.start()

    def wait(self):
        if self._thread:
            self._thread.join()

    def _push(self, it, level):
        try:
            remote = self._fetch_state()
            if remote and remote.get("run_id") != self.run_id and remote.get("it", -1) > it:
                self.log(event="git_sync", ok=False, it=it,
                         error=f"backup on GitHub is further along (it {remote['it']} from "
                               f"{remote.get('host')}); not overwriting it")
                return
            state = dict(it=it, level=level, run_id=self.run_id, host=socket.gethostname(),
                         time=time.strftime("%Y-%m-%d %H:%M:%S"))
            env = dict(os.environ)
            if not self._config("user.email"):
                env.update(GIT_AUTHOR_NAME="ghostgate-trainer", GIT_COMMITTER_NAME="ghostgate-trainer",
                           GIT_AUTHOR_EMAIL="ghostgate-trainer@users.noreply.github.com",
                           GIT_COMMITTER_EMAIL="ghostgate-trainer@users.noreply.github.com")
            with tempfile.TemporaryDirectory() as td:
                env["GIT_INDEX_FILE"] = os.path.join(td, "index")
                sp = os.path.join(td, "state.json")
                with open(sp, "w") as f:
                    json.dump(state, f, indent=1)
                entries = [("state.json", sp)] + [(n, os.path.join(self.run_dir, n)) for n in FILES
                                                   if os.path.exists(os.path.join(self.run_dir, n))]
                for name, path in entries:
                    blob = self._git("hash-object", "-w", path).decode().strip()
                    self._git("update-index", "--add", "--cacheinfo", f"100644,{blob},{self.rel}/{name}", env=env)
                tree = self._git("write-tree", env=env).decode().strip()
            commit = self._git("commit-tree", tree, "-m", f"Training checkpoint: iteration {it}, level {level}",
                               env=env).decode().strip()
            self._git("push", "-q", "-f", self.remote, f"{commit}:refs/heads/{self.branch}")
            self.log(event="git_sync", ok=True, it=it, level=level, branch=self.branch)
        except Exception as e:  # never let a backup failure stop training
            self.log(event="git_sync", ok=False, it=it, error=str(e)[:300])

    def _config(self, key):
        r = subprocess.run(["git", "config", key], cwd=self.root, capture_output=True)
        return r.stdout.decode().strip()
