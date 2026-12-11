"""Cross-play: each detector also trains against the OTHER models' attackers.

Each trainer (GNN, CNN, RNN) normally only practises against its own attacker, so it can be blind
to tricks another attacker discovered (head-to-head at level 4: the GNN caught only 27% of the CNN
attacker's trojans). With cross-play, every trainer reads the latest attacker from its sibling
repos' checkpoints (folders next to its own: self-testing-model, CNN-model, RNN-model) and mixes
their trojans into its training batches. The attackers are reloaded whenever their checkpoint file
changes, so each detector keeps up with the others' newest tricks. Nothing is shared over the
network: it only reads the sibling folders' runs/<name>/latest.pt on the same machine.

The transformer trojan generator (ghostgate-trojan-maker) joins as "gen" when its package
(ghostgate_gen) is installed: its trojans are built gate by gate instead of from templates, so they
add shapes none of the GNN-style attackers make. If ghostgate_gen isn't importable it is skipped.
"""
import os
import time

import torch

from . import circuit as C
from .models import Attacker

# sibling repo folder (lower case) -> short name
SIBLINGS = {"self-testing-model": "gnn", "cnn-model": "cnn", "rnn-model": "rnn",
            "ghostgate-trojan-maker": "gen"}


def repo_root(path):
    p = os.path.abspath(path)
    while True:
        if os.path.exists(os.path.join(p, ".git")):
            return p
        q = os.path.dirname(p)
        if q == p:
            return None
        p = q


def discover(run_dir):
    """{short name: checkpoint path} of the sibling repos' attackers (never this repo's own)."""
    root = repo_root(run_dir) or os.path.abspath(".")
    run_name = os.path.basename(os.path.normpath(run_dir))
    parent = os.path.dirname(root)
    own = os.path.normcase(os.path.realpath(root))
    try:
        entries = sorted(os.listdir(parent))
    except OSError:
        return {}
    out = {}
    for e in entries:
        name = SIBLINGS.get(e.lower())
        d = os.path.join(parent, e)
        if not name or name in out or os.path.normcase(os.path.realpath(d)) == own:
            continue
        for f in ("latest.pt", "best.pt"):
            p = os.path.join(d, "runs", run_name, f)
            if os.path.exists(p):
                out[name] = p
                break
    return out


def load_attacker(path, retries=5):
    for i in range(retries):
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            break
        except Exception:  # being rewritten by its trainer right now: try again shortly
            if i == retries - 1:
                raise
            time.sleep(2)
    a = ck["args"]
    att = Attacker(C.NUM_FEATURES, a.get("att_hid", a.get("hid", 64)), a.get("att_layers", 4))
    att.load_state_dict({k: v.float() for k, v in ck["att"].items()})
    att.eval()
    for p in att.parameters():
        p.requires_grad_(False)
    return att, ck["state"]["it"]


def load_generator(path, retries=5):
    """The trojan generator from ghostgate-trojan-maker (needs its package, ghostgate_gen)."""
    from ghostgate_gen.model import Generator  # optional dependency: ImportError -> generator skipped
    for i in range(retries):
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            break
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(2)
    gen = Generator(**ck["config"])
    gen.load_state_dict(ck["gen"])
    gen.eval()
    for p in gen.parameters():
        p.requires_grad_(False)
    return gen, ck["state"]["it"]


class CrossPlay:
    def __init__(self, paths, log):
        self.paths, self.log, self.atts = dict(paths), log, {}

    def reload(self):
        """Load any sibling attacker whose checkpoint changed since last time."""
        for name, p in self.paths.items():
            try:
                mt = os.path.getmtime(p)
                if name in self.atts and self.atts[name][2] == mt:
                    continue
                att, it = (load_generator if name == "gen" else load_attacker)(p)
                self.atts[name] = (att, it, mt)
                self.log(event="crossplay_attacker_loaded", name=name, it=it)
            except Exception as e:
                self.log(event="crossplay_attacker_failed", name=name, error=str(e)[:200])

    def names(self):
        return list(self.atts)

    def get(self, name):
        return self.atts[name][0]

    def sample(self, name, rng, level):
        """One trojan attempt by foreign model `name`: {"g": graph or None, "rate": trigger rate, ...}."""
        if name == "gen":
            from ghostgate_gen.train import rollout
            with torch.no_grad():
                return rollout(self.get(name), rng, level)
        from .selfplay import attack
        with torch.no_grad():
            return attack(self.get(name), rng, level)
