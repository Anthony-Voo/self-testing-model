"""Never-ending self-play: an attacker learns to hide hardware trojans, a detector learns to find them.

Honesty mechanisms (so "getting better" means something):
  * A FIXED held-out benchmark per difficulty level, never trained on, scored every --eval-every iters.
  * best.pt is only replaced when the held-out score improves.
  * A league of frozen past attackers keeps the detector from forgetting old tricks (no cycling).
  * The exam also contains trojans from frozen snapshots of this run's own trained attacker, so
    "best" means hard to fool, not just good at the hand-made baseline trojans.
  * Clean and trojaned circuits are balanced in every training batch, so flagging everything
    is never the safe bet (keeps false alarms down).
  * When the AVERAGE of the last few exams clears the bar (and the live attacker is caught), difficulty
    goes up (bigger circuits, new exam), so there is always something left to learn.
  * Training also uses windows cut out of REAL hardware designs (ghostgate.realdesigns), but the exam
    stays synthetic, so scores before and after stay comparable. Whole designs that are never trained
    on (and a real, human-made trojan) are scored separately at every eval (`real_eval`).
"""
import argparse
import contextlib
import json
import math
import os
import random
import signal
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import circuit as C
from . import realdesigns as RD
from .crossplay import CrossPlay, discover
from .gitsync import GitSync
from .models import Attacker, Detector

EPS = 1e-3  # max trigger activation rate under random vectors (else trivially caught by functional test)
BENCH_VERSION = 5  # v2: + camo trojans. v3: + frozen-attacker trojans. v4: calibrated cutoff. v5: live trojans only
EXAM_ATTACKERS = 3  # frozen attacker snapshots in the exam
EXAM_PER_ATTACKER = 50


# ------------------------------------------------------------------ helpers
def level_cfg(level):
    s = 1.5 ** level
    return dict(gates=(int(30 * s), int(120 * s)), inputs=(8, int(min(32 * s, 256))))


# Real-design windows for TRAINING (set by main). Off while building exams and monitors, so those stay
# exactly as before (and draw the same random numbers) whether or not real designs are in use.
REAL = {"lib": None, "frac": 0.0, "on": True}


@contextlib.contextmanager
def synthetic_only():
    was = REAL["on"]
    REAL["on"] = False
    try:
        yield
    finally:
        REAL["on"] = was


def clean_circuit(rng, level):
    cfg = level_cfg(level)
    lib = REAL["lib"]
    if lib is not None and REAL["on"] and REAL["frac"] > 0 and rng.random() < REAL["frac"]:
        return lib.window(rng, int(rng.integers(*cfg["gates"])))
    return C.random_circuit(rng, int(rng.integers(*cfg["inputs"])), int(rng.integers(*cfg["gates"])))


def graph(c, vals):
    src, dst = c.edges()
    return dict(x=torch.from_numpy(C.features(c, vals)), src=torch.from_numpy(src), dst=torch.from_numpy(dst),
                y=torch.tensor(c.labels, dtype=torch.float32), troj=float(any(c.labels)))


def collate(gs):
    xs, ss, ds, ys, bs, off = [], [], [], [], [], 0
    for i, g in enumerate(gs):
        n = g["x"].size(0)
        xs.append(g["x"]); ys.append(g["y"]); ss.append(g["src"] + off); ds.append(g["dst"] + off)
        bs.append(torch.full((n,), i, dtype=torch.long))
        off += n
    return dict(x=torch.cat(xs), src=torch.cat(ss), dst=torch.cat(ds), y=torch.cat(ys), batch=torch.cat(bs),
                troj=torch.tensor([g["troj"] for g in gs]), B=len(gs))


def graph_max(node_vals, batch, B):
    return torch.full((B,), -1e9).scatter_reduce(0, batch, node_vals, "amax")


def attack(att, rng, level, greedy=False):
    """One attacker rollout on a fresh clean circuit."""
    c = clean_circuit(rng, level)
    vals = C.simulate(c, rng=rng)
    g = graph(c, vals)
    fo = c.fanouts()
    vmask = torch.from_numpy(C.victim_candidates(c, fo))

    def allowed(v):
        m = torch.ones(c.n, dtype=torch.bool)
        m[list(C.fanout_cone(c, v, fo))] = False
        return m

    a, logp, ent = att.act(g["x"], g["src"], g["dst"], vmask, allowed, greedy=greedy)
    if a is None:
        return dict(logp=logp, ent=ent, g=None, rate=1.0)
    tc, trig, active = C.insert_trojan(c, a["victim"], a["triggers"], a["trig_style"], a["payload_style"],
                                       vals.mean(1))
    tv = C.simulate(tc, rng=rng)
    rate = float((tv[trig] == active).mean())
    dead = rate <= EPS and not C.is_live(tc, trig, active, tv, EPS)
    if dead:  # can never fire: dead logic, not a trojan. Invalid, with the largest penalty
        rate = 1.0
    return dict(logp=logp, ent=ent, g=graph(tc, tv), rate=rate, action=a, dead=dead)


def baseline_samples(rng, level, n_clean, n_rand, n_stealth, n_camo=0):
    out = []
    for _ in range(n_clean):
        c = clean_circuit(rng, level)
        out.append(graph(c, C.simulate(c, rng=rng)))
    for kind, n in (("random", n_rand), ("stealthy", n_stealth), ("camo", n_camo)):
        while n > 0:
            c = clean_circuit(rng, level)
            r = C.random_trojan(rng, c, C.simulate(c, rng=rng), EPS, stealthy=kind == "stealthy",
                                camo=kind == "camo")
            if r:
                out.append(graph(*r))
                n -= 1
    return out


def benchmark_kinds(n=150):
    """Label of each make_benchmark() entry, in order."""
    return ["clean"] * n + ["random"] * n + ["stealthy"] * n + ["camo"] * n


def detector_spec(det):
    """How to rebuild a detector from a checkpoint (used by ghostgate.compare)."""
    cls = type(det)
    return {"class": f"{cls.__module__}:{cls.__name__}", "config": dict(getattr(det, "config", {}))}


def make_benchmark(level, seed=12345, n=150):
    """Fixed exam: n clean + n random + n stealthy (v1 part, unchanged) + n camouflaged trojans (v2)."""
    rng = np.random.default_rng(seed + 1000 * level)
    bench = baseline_samples(rng, level, n, n, n)
    rng2 = np.random.default_rng(seed + 1000 * level + 7)
    return bench + baseline_samples(rng2, level, 0, 0, 0, n_camo=n)


def exam_attacker_part(level, snapshots, att_hid, att_layers, seed=4242, per=EXAM_PER_ATTACKER):
    """Exam trojans made by frozen attacker snapshots. Deterministic for given weights, so the exam
    is identical after a restart. Makes 'best' mean 'also hard to fool', not just 'good at baselines'."""
    if not snapshots:
        return []
    att = Attacker(C.NUM_FEATURES, att_hid, att_layers)
    out = []
    for j, sd in enumerate(snapshots):
        att.load_state_dict(sd)
        rng = np.random.default_rng(seed + 1000 * level + j)
        torch.manual_seed(seed + 1000 * level + j)
        made, tries = 0, 0
        with torch.no_grad():
            while made < per and tries < 20 * per:  # older attackers mostly made dead trojans: more tries
                tries += 1
                r = attack(att, rng, level)
                if r["g"] is not None and r["rate"] <= EPS:
                    out.append(r["g"])
                    made += 1
    return out


def auc(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    npos, nneg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - npos * (npos + 1) / 2) / max(npos * nneg, 1))


@torch.no_grad()
def calibration_set(level, snapshots, att_hid, att_layers, seed=99991):
    """Practice circuits for choosing the decision cutoff: same mix as the exam, different seeds,
    never the exam itself (choosing the cutoff on the exam would be grading your own homework)."""
    rng = np.random.default_rng(seed + 1000 * level)
    return (baseline_samples(rng, level, 150, 40, 40, 40)
            + exam_attacker_part(level, snapshots, att_hid, att_layers, seed=seed + 17, per=25))


@torch.no_grad()
def calibrate(det, gs, chunk=64):
    """Logit cutoff that maximises balanced accuracy (catch rate vs. false alarms) on gs."""
    det.eval()
    z, lab = [], []
    for i in range(0, len(gs), chunk):
        b = collate(gs[i:i + chunk])
        z += graph_max(det(b["x"], b["src"], b["dst"], b["batch"]), b["batch"], b["B"]).tolist()
        lab += b["troj"].tolist()
    det.train()
    z, lab = np.array(z), np.array(lab)
    pos, neg = np.sort(z[lab == 1]), np.sort(z[lab == 0])
    if not len(pos) or not len(neg):
        return 0.0
    u = np.unique(z)
    cands = np.concatenate([[u[0] - 1.0], (u[:-1] + u[1:]) / 2, [u[-1] + 1.0]])
    tpr = 1 - np.searchsorted(pos, cands, side="right") / len(pos)
    fpr = 1 - np.searchsorted(neg, cands, side="right") / len(neg)
    bal = (tpr + 1 - fpr) / 2
    best = np.flatnonzero(bal >= bal.max() - 1e-12)
    return float(np.median(cands[best]))  # middle of the best range: most margin both ways


def evaluate(det, gs, chunk=64, thr=0.0):
    """Exam metrics; a circuit / gate is flagged when its logit exceeds `thr` (the calibrated cutoff)."""
    det.eval()
    gscore, glab, tp = [], [], np.zeros(3)  # tp, fp, fn (node level, trojan graphs only)
    for i in range(0, len(gs), chunk):
        b = collate(gs[i:i + chunk])
        p = torch.sigmoid(det(b["x"], b["src"], b["dst"], b["batch"]) - thr)
        gscore += graph_max(p, b["batch"], b["B"]).tolist()
        glab += b["troj"].tolist()
        on_troj = b["troj"][b["batch"]] == 1
        pred, y = (p > 0.5) & on_troj, (b["y"] == 1)
        tp += [(pred & y).sum(), (pred & ~y).sum(), (~pred & y & on_troj).sum()]
    det.train()
    s, l = np.array(gscore), np.array(glab)
    rate = lambda a: float((a > 0.5).mean()) if a.size else float("nan")
    tpr, fpr = rate(s[l == 1]), rate(s[l == 0])
    prec, rec = tp[0] / max(tp[0] + tp[1], 1), tp[0] / max(tp[0] + tp[2], 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return dict(tpr=tpr, fpr=fpr, bal_acc=(tpr + 1 - fpr) / 2, auc=auc(s, l), node_f1=float(f1),
                node_prec=float(prec), node_rec=float(rec))


def compact(sd):
    """Half-precision copy of an attacker snapshot (keeps checkpoints under GitHub's 100 MB file limit;
    load_state_dict casts back to full precision)."""
    return {k: (v.detach().clone().half() if v.is_floating_point() else v.detach().clone()) for k, v in sd.items()}


def league_add(st, sd, n_recent, n_history):
    """League = the n_recent newest attacker snapshots + n_history older ones sampled uniformly from the
    whole run (reservoir sampling). Old tricks stay in training, so the detector doesn't forget them."""
    rec, hist = st["league_recent"], st["league_hist"]
    rec.append(sd)
    if len(rec) > n_recent:
        old = rec.pop(0)
        st["league_evicted"] += 1
        if len(hist) < n_history:
            hist.append(old)
        else:
            j = random.randrange(st["league_evicted"])
            if j < n_history:
                hist[j] = old
    st["league"] = hist + rec  # newest last


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    for _ in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: a sibling trainer is reading this file (cross-play); retry
            time.sleep(0.5)
    os.replace(tmp, path)


@torch.no_grad()
def crossplay_check(det, cp, level, thr, per=30):
    """Catch rate on fresh trojans from each foreign attacker (a monitor, not part of the exam)."""
    out = {}
    frng = np.random.default_rng(31337 + level)
    for name in cp.names():
        gs, tries = [], 0
        while len(gs) < per and tries < 3 * per:
            tries += 1
            r = cp.sample(name, frng, level)
            if r["g"] is not None and r["rate"] <= EPS:
                gs.append(r["g"])
        if gs:
            out[name] = round(evaluate(det, gs, thr=thr)["tpr"], 3)
    return out


def real_holdout_set(lib, level, n=60, seed=5150):
    """Fixed test windows from the HELD-OUT real designs: n clean + n with baseline trojans."""
    if lib is None or not len(lib):
        return []
    rng = np.random.default_rng(seed + 1000 * level)
    cfg = level_cfg(level)
    clean, troj, tries = [], [], 0
    while len(clean) < n:
        c = lib.window(rng, int(rng.integers(*cfg["gates"])))
        clean.append(graph(c, C.simulate(c, rng=rng)))
    while len(troj) < n and tries < 10 * n:
        tries += 1
        c = lib.window(rng, int(rng.integers(*cfg["gates"])))
        k = len(troj) % 3
        r = C.random_trojan(rng, c, C.simulate(c, rng=rng), EPS, stealthy=k == 1, camo=k == 2)
        if r:
            troj.append(graph(*r))
    return clean + troj


@torch.no_grad()
def real_eval(det, thr, windows, probes):
    """Monitor on hardware the detector never trained on (not part of the exam, never used for 'best').
    windows: held-out real-design windows (clean + trojaned) -> catch rate, false alarms, AUC.
    probes: whole designs (name, graph, trojan-gate mask or None) -> clean gates flagged, and for a real
    trojan the rank of its most suspicious gate (1 = the detector's top suspect is trojan logic)."""
    out = {}
    if windows:
        m = evaluate(det, windows, thr=thr)
        out["windows"] = {k: round(m[k], 4) for k in ("tpr", "fpr", "bal_acc", "auc", "node_f1")}
    det.eval()
    for name, g, truth in probes:
        z = det(g["x"], g["src"], g["dst"]).numpy()
        flag = z > thr
        rec = {"gates": int(len(z)), "flagged": int(flag.sum())}
        if truth is not None:
            order = np.argsort(-z)
            rec["trojan_gates"] = int(truth.sum())
            rec["trojan_flagged"] = int((flag & truth).sum())
            rec["clean_flagged"] = int((flag & ~truth).sum())
            rec["first_trojan_rank"] = int(np.flatnonzero(truth[order])[0]) + 1
            rec["trojan_in_top20"] = int(truth[order[:20]].sum())
        out[name] = rec
    det.train()
    return out


def load_probes(folder):
    """Whole real designs for real_eval: every .bench(.gz) in `folder`; a <name>.truth file next to one
    lists its trojan gates (net names, one per line)."""
    probes = []
    if not folder or not os.path.isdir(folder):
        return probes
    for f in sorted(os.listdir(folder)):
        name = RD.design_name(f)
        if name is None:
            continue
        c = RD.read_bench(os.path.join(folder, f))
        g = graph(c, C.simulate(c, rng=np.random.default_rng(0)))
        truth = None
        tp = os.path.join(folder, name + ".truth")
        if os.path.exists(tp):
            want = {l.strip() for l in open(tp) if l.strip()}
            truth = np.array([nm in want for nm in c.names])
        probes.append((name, g, truth))
    return probes


# ------------------------------------------------------------------ main loop
def main(argv=None, make_detector=None, add_args=None, default_run_dir="runs/default"):
    """make_detector(args) -> nn.Module with forward(x, src, dst, batch) returning per-node logits.
    Defaults to the GNN detector. Other repos (CNN, RNN) plug their own model in here so every
    detector trains in the same self-play game and is scored on the same exams."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", default=default_run_dir)
    ap.add_argument("--max-iters", type=int, default=0, help="0 = run forever")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--attack-batch", type=int, default=16)
    ap.add_argument("--det-steps", type=int, default=2)
    ap.add_argument("--hid", type=int, default=64, help="detector width")
    ap.add_argument("--att-hid", type=int, default=128, help="attacker width")
    ap.add_argument("--att-layers", type=int, default=6, help="attacker message-passing layers")
    ap.add_argument("--reward-temp", type=float, default=4.0,
                    help="attacker reward = sigmoid(-detector logit / temp): graded even when the detector is confident")
    ap.add_argument("--lr-det", type=float, default=1e-3)
    ap.add_argument("--lr-att", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--league-every", type=int, default=500)
    ap.add_argument("--league-recent", type=int, default=8, help="newest attacker snapshots kept for training")
    ap.add_argument("--league-history", type=int, default=8,
                    help="older snapshots kept, sampled from the whole run (prevents forgetting)")
    ap.add_argument("--levelup-patience", type=int, default=3, help="number of recent evals averaged for level-up")
    ap.add_argument("--plateau-evals", type=int, default=40,
                    help="also level up when the best score hasn't improved for this many evals ...")
    ap.add_argument("--plateau-min-bal-acc", type=float, default=0.90,
                    help="... provided the recent average balanced accuracy is at least this")
    ap.add_argument("--levelup-bal-acc", type=float, default=0.975, help="level up when mean balanced accuracy >= this")
    ap.add_argument("--levelup-f1", type=float, default=0.97, help="... and mean trojan-gate F1 >= this")
    ap.add_argument("--levelup-live", type=float, default=0.95, help="... and the live attacker is caught this often")
    ap.add_argument("--max-level", type=int, default=10)
    ap.add_argument("--reset-level", type=int, default=None,
                    help="move this run to level N, keeping its trained models (applied once: safe to leave in the command)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--git-sync", action="store_true",
                    help="back up checkpoints + log to the repo's `checkpoints` branch, and resume from it if it is newer")
    ap.add_argument("--sync-every-min", type=float, default=30.0, help="minutes between automatic backups")
    ap.add_argument("--no-crossplay", action="store_true",
                    help="don't train against the sibling repos' attackers (cross-play is on by default)")
    ap.add_argument("--crossplay", nargs="*", default=None, metavar="NAME=CKPT",
                    help="foreign attacker checkpoints (default: sibling folders' runs/<name>/latest.pt)")
    ap.add_argument("--crossplay-frac", type=float, default=0.4,
                    help="foreign-attacker trojans per batch, as a share of the own/league trojans")
    ap.add_argument("--crossplay-reload", type=int, default=500, help="check for newer foreign attackers every N iters")
    ap.add_argument("--real-designs", default=None,
                    help="folder of real gate-level designs (.bench/.bench.gz) to cut training windows from "
                         "(default: designs/ in the self-testing-model repo; '' to turn off)")
    ap.add_argument("--real-frac", type=float, default=0.3,
                    help="share of training circuits that are windows of real designs (the exam stays synthetic)")
    ap.add_argument("--real-holdout", default="csaw_c1,epfl_i2c,epfl_max",
                    help="comma-separated design-name prefixes never trained on, kept for real_eval")
    if add_args:
        add_args(ap)
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads)
    os.makedirs(args.run_dir, exist_ok=True)
    ck_latest, ck_best = os.path.join(args.run_dir, "latest.pt"), os.path.join(args.run_dir, "best.pt")
    logf = open(os.path.join(args.run_dir, "log.jsonl"), "a", buffering=1)

    def log(**kw):
        kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        logf.write(json.dumps(kw) + "\n")
        print(json.dumps(kw), flush=True)

    det = make_detector(args) if make_detector else Detector(C.NUM_FEATURES, args.hid, 6)
    att = Attacker(C.NUM_FEATURES, args.att_hid, args.att_layers)
    opt_d = torch.optim.Adam(det.parameters(), lr=args.lr_det)
    opt_a = torch.optim.Adam(att.parameters(), lr=args.lr_att)
    st = dict(it=0, level=0, best={}, baseline=0.0, aced=0, league=[], league_recent=[], league_hist=[],
              league_evicted=0)
    sync = None
    if args.git_sync:
        sync = GitSync(args.run_dir, log, every_min=args.sync_every_min)
        local_it = torch.load(ck_latest, weights_only=False)["state"]["it"] if os.path.exists(ck_latest) else -1
        restored = sync.restore_if_newer(local_it)
        if restored:
            log(event="restored_from_github", it=restored["it"], level=restored["level"], from_host=restored.get("host"))
        else:
            log(event="git_sync_ready", local_it=local_it, branch=sync.branch, every_min=args.sync_every_min)
    if os.path.exists(ck_latest):
        ck = torch.load(ck_latest, weights_only=False)
        det.load_state_dict(ck["det"]); opt_d.load_state_dict(ck["opt_d"])
        st = ck["state"]
        try:
            att.load_state_dict(ck["att"]); opt_a.load_state_dict(ck["opt_a"])
        except (RuntimeError, ValueError, KeyError):
            # attacker architecture changed (stronger attacker): keep the trained detector, start a new
            # attacker from scratch; the old league is incompatible, so drop it
            st["league"], st["baseline"] = [], 0.0
            st["league_recent"], st["league_hist"], st["league_evicted"] = [], [], 0
            log(event="attacker_reset", reason="new attacker architecture", att_hid=args.att_hid,
                att_layers=args.att_layers)
        log(event="resumed", it=st["it"], level=st["level"])
    if "league_recent" not in st:  # older checkpoints: one flat list of the newest snapshots
        old = st.get("league", [])
        st["league_recent"] = old[-args.league_recent:]
        st["league_hist"] = old[:-args.league_recent][-args.league_history:] if len(old) > args.league_recent else []
        st["league_evicted"] = len(st["league_hist"])
    memo = {}  # shrink stored snapshots to half precision, keeping shared ones shared
    half = lambda sd: memo.setdefault(id(sd), compact(sd))
    st["league_recent"] = [half(x) for x in st["league_recent"]]
    st["league_hist"] = [half(x) for x in st["league_hist"]]
    st["exam_att"] = [half(x) for x in st.get("exam_att", [])]
    st["league"] = st["league_hist"] + st["league_recent"]
    st.setdefault("since_best", 0)
    if st.get("bench_version") != BENCH_VERSION:
        # harder exam: old best scores are not comparable, so best.pt restarts its record
        if st["it"]:
            if os.path.exists(ck_best):  # keep the best model under the old exam
                import shutil
                shutil.copyfile(ck_best, os.path.join(args.run_dir, f"best_v{st.get('bench_version', 1)}.pt"))
            log(event="benchmark_upgraded", version=BENCH_VERSION, old_best=st["best"])
        st["bench_version"], st["best"], st["aced"] = BENCH_VERSION, {}, 0
        st["recent"], st["since_best"] = [], 0  # level-up averages restart on the new exam
        st["exam_att"] = [sd for sd in st["league"][-EXAM_ATTACKERS:]]
    st.setdefault("recent", [])
    if args.reset_level is not None and st.get("reset_applied") != args.reset_level:
        old = st["level"]
        st["level"], st["recent"], st["since_best"] = args.reset_level, [], 0
        st["exam_att"] = st["league"][-EXAM_ATTACKERS:]  # current attackers sit this level's exam
        st["reset_applied"] = args.reset_level
        log(event="level_reset", from_level=old, to_level=args.reset_level, it=st["it"])
    rng = np.random.default_rng(args.seed + st["it"])
    torch.manual_seed(args.seed + st["it"]); random.seed(args.seed + st["it"])
    league_att = Attacker(C.NUM_FEATURES, args.att_hid, args.att_layers)
    # real designs: training windows from most of them; the held-out ones (and whole-design probes) are
    # only ever used for the real_eval monitor
    rdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "designs") if args.real_designs is None \
        else args.real_designs
    hold = tuple(x.strip() for x in args.real_holdout.split(",") if x.strip())
    train_lib = RD.Library(RD.load_folder(rdir, skip_prefixes=hold)) if rdir else None
    hold_lib = RD.Library({k: v for k, v in RD.load_folder(rdir).items() if k.startswith(hold)}) \
        if rdir and hold else None
    REAL["lib"] = train_lib if train_lib is not None and len(train_lib) else None
    REAL["frac"] = args.real_frac
    probes = load_probes(os.path.join(rdir, "probes")) if rdir else []
    log(event="real_designs", train=train_lib.names if train_lib else [], frac=args.real_frac,
        holdout=hold_lib.names if hold_lib else [], probes=[p[0] for p in probes])
    real_windows = {}

    def build_exam(level):
        with synthetic_only():  # exam + practice set don't change (or draw different randoms) with real designs
            base = make_benchmark(level)
            extra = exam_attacker_part(level, st.get("exam_att", []), args.att_hid, args.att_layers)
            calib = calibration_set(level, st.get("exam_att", []), args.att_hid, args.att_layers)
        real_windows[level] = real_holdout_set(hold_lib, level)
        return base + extra, extra, calib

    bench, bench_att, calib = build_exam(st["level"])

    cp, paths = None, {}
    if not args.no_crossplay:
        paths = dict(x.split("=", 1) for x in args.crossplay) if args.crossplay else discover(args.run_dir)
        if paths:
            cp = CrossPlay(paths, log)
            cp.reload()
    log(event="crossplay_ready" if cp and cp.atts else "crossplay_off",
        attackers=cp.names() if cp else [], paths=paths)

    def checkpoint(path=ck_latest):
        atomic_save(dict(det=det.state_dict(), det_spec=detector_spec(det), att=att.state_dict(),
                         opt_d=opt_d.state_dict(),
                         opt_a=opt_a.state_dict(), state=st, args=vars(args),
                         threshold=st.get("thr", 0.0)), path)

    stop = {"flag": False}
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.update(flag=True))
    log(event="start", level=st["level"], cfg=level_cfg(st["level"]), threads=args.threads,
        detector=detector_spec(det)["class"], detector_params=sum(p.numel() for p in det.parameters()))

    t0 = time.time()
    while not stop["flag"] and (args.max_iters == 0 or st["it"] < args.max_iters):
        st["it"] += 1
        lvl = st["level"]

        # ---- 1. attacker plays against the current detector (REINFORCE)
        ro = [attack(att, rng, lvl) for _ in range(args.attack_batch)]
        valid = [r for r in ro if r["g"] is not None and r["rate"] <= EPS]
        rewards = torch.full((len(ro),), -1.0)
        if valid:
            b = collate([r["g"] for r in valid])
            with torch.no_grad():
                logit = det(b["x"], b["src"], b["dst"], b["batch"])
            y = b["y"] == 1
            # How exposed is the trojan? Its most suspicious gate's logit, relative to the most
            # suspicious *innocent* gate (what the defender would have to flag first).
            zt = graph_max(torch.where(y, logit, torch.full_like(logit, -1e9)), b["batch"], b["B"])
            zc = graph_max(torch.where(~y, logit, torch.full_like(logit, -1e9)), b["batch"], b["B"])
            evade = 0.5 * torch.sigmoid(-zt / args.reward_temp) + 0.5 * torch.sigmoid((zc - zt) / args.reward_temp)
        vi = 0
        for i, r in enumerate(ro):
            if r["g"] is None:
                continue
            if r["rate"] <= EPS:
                rewards[i] = evade[vi]; vi += 1
            else:  # trigger fires too often: graded penalty so it learns to pick rarer conditions
                rewards[i] = -0.5 - 0.5 * min(1.0, math.log10(r["rate"] / EPS) / 3)
        adv = (rewards - st["baseline"]) / (rewards.std() + 0.1)
        st["baseline"] = 0.95 * st["baseline"] + 0.05 * float(rewards.mean())
        logps = torch.stack([torch.as_tensor(r["logp"]) for r in ro])
        ents = torch.stack([torch.as_tensor(r["ent"]) for r in ro])
        loss_a = -(adv * logps).mean() - args.ent_coef * ents.mean()
        opt_a.zero_grad(); loss_a.backward()
        torch.nn.utils.clip_grad_norm_(att.parameters(), 1.0); opt_a.step()

        # ---- 2. detector trains on: live attacker + league of past attackers + baselines + clean
        data = [r["g"] for r in valid]
        if st["league"]:
            with torch.no_grad():
                for _ in range(max(6, 3 * len(data) // 4)):
                    league_att.load_state_dict(random.choice(st["league"]))
                    r = attack(league_att, rng, lvl)
                    if r["g"] is not None and r["rate"] <= EPS:
                        data.append(r["g"])
        if cp and cp.atts:  # cross-play: trojans from the other models' attackers
            names = cp.names()
            with torch.no_grad():
                for j in range(max(2 * len(names), int(args.crossplay_frac * len(data)))):
                    r = cp.sample(names[j % len(names)], rng, lvl)
                    if r["g"] is not None and r["rate"] <= EPS:
                        data.append(r["g"])
        n_troj = len(data) + 12  # + 4 random, 4 stealthy, 4 camouflaged baseline trojans below
        # as many clean circuits as trojaned ones: otherwise "flag everything" is rewarded (false alarms)
        data += baseline_samples(rng, lvl, n_clean=n_troj, n_rand=4, n_stealth=4, n_camo=4)
        for _ in range(args.det_steps):
            b = collate(data)
            logit = det(b["x"], b["src"], b["dst"], b["batch"])
            pos = b["y"].sum().clamp(min=1)
            pw = ((b["y"].numel() - pos) / pos).clamp(max=50.0)
            loss_n = F.binary_cross_entropy_with_logits(logit, b["y"], pos_weight=pw)
            loss_g = F.binary_cross_entropy_with_logits(graph_max(logit, b["batch"], b["B"]), b["troj"])
            loss_d = loss_n + loss_g
            opt_d.zero_grad(); loss_d.backward()
            torch.nn.utils.clip_grad_norm_(det.parameters(), 1.0); opt_d.step()

        if st["it"] % 20 == 0:
            log(event="train", it=st["it"], level=lvl, det_loss=round(loss_d.item(), 4),
                att_reward=round(float(rewards.mean()), 4), att_valid=len(valid) / len(ro),
                att_dead=round(sum(r.get("dead", False) for r in ro) / len(ro), 3),
                att_evasion=round(float(evade.mean()), 4) if valid else None,
                att_caught=round(float((zt > st.get("thr", 0.0)).float().mean()), 3) if valid else None,
                it_per_s=round(20 / (time.time() - t0), 2))
            t0 = time.time()

        if cp and st["it"] % args.crossplay_reload == 0:
            cp.reload()

        if st["it"] % args.league_every == 0:
            league_add(st, compact(att.state_dict()), args.league_recent, args.league_history)
            if not st.get("exam_att"):  # fresh run: first trained attacker joins the exam (exam changes once)
                st["exam_att"] = [st["league"][-1]]
                bench, bench_att, calib = build_exam(lvl)
                st["best"].pop(str(lvl), None)
                st["recent"] = []
                log(event="exam_updated", reason="first attacker snapshot frozen into the exam", level=lvl)

        # ---- 3. honest scoreboard on the fixed held-out benchmark
        if st["it"] % args.eval_every == 0:
            st["thr"] = calibrate(det, calib)  # re-tune the cutoff on practice circuits, then sit the exam
            m = evaluate(det, bench, thr=st["thr"])
            m["cutoff_logit"] = st["thr"]
            with torch.no_grad(), synthetic_only():  # can the *live* attacker still fool it on fresh circuits?
                live = [attack(att, rng, lvl, greedy=True) for _ in range(40)]
                live = [r["g"] for r in live if r["g"] is not None and r["rate"] <= EPS]
            m["live_attacker_detected"] = evaluate(det, live, thr=st["thr"])["tpr"] if live else None
            m["exam_attacker_caught"] = evaluate(det, bench_att, thr=st["thr"])["tpr"] if bench_att else None
            if cp and cp.atts:  # monitor only (not part of the exam): catch rate on each foreign attacker
                with synthetic_only():
                    m["crossplay_caught"] = crossplay_check(det, cp, lvl, st["thr"])
            if real_windows.get(lvl) or probes:  # monitor only: hardware it never trained on
                m["real_eval"] = real_eval(det, st["thr"], real_windows.get(lvl), probes)
            score = m["bal_acc"] + m["node_f1"]
            key = str(lvl)
            improved = score > st["best"].get(key, -1)
            if improved:
                st["best"][key] = score
                checkpoint(ck_best)
            st["since_best"] = 0 if improved else st["since_best"] + 1
            log(event="eval", it=st["it"], level=lvl, **{k: (round(v, 4) if isinstance(v, float) else v)
                                                       for k, v in m.items()}, best=improved)
            # level up on the AVERAGE of the last few exams (one noisy exam neither blocks nor triggers it)
            live_rate = m["live_attacker_detected"] if m["live_attacker_detected"] is not None else 1.0
            st["recent"] = (st["recent"] + [(m["bal_acc"], m["node_f1"], live_rate)])[-args.levelup_patience:]
            mean = [float(np.mean(col)) for col in zip(*st["recent"])]
            ready = (len(st["recent"]) == args.levelup_patience and mean[0] >= args.levelup_bal_acc
                     and mean[1] >= args.levelup_f1 and mean[2] >= args.levelup_live)
            # plateau rule: stopped improving here and already decent -> move on rather than stall forever
            plateau = (not ready and st["since_best"] >= args.plateau_evals
                       and len(st["recent"]) == args.levelup_patience and mean[0] >= args.plateau_min_bal_acc)
            if (ready or plateau) and lvl < args.max_level:
                st["level"], st["recent"], st["since_best"] = lvl + 1, [], 0
                st["exam_att"] = st["league"][-EXAM_ATTACKERS:]  # freshest attackers join the new level's exam
                bench, bench_att, calib = build_exam(st["level"])
                log(event="level_up", level=st["level"], cfg=level_cfg(st["level"]),
                    reason="passed" if ready else f"plateau ({args.plateau_evals} evals without improvement)",
                    from_mean=dict(bal_acc=round(mean[0], 4), node_f1=round(mean[1], 4), live=round(mean[2], 4)))
            checkpoint()
            if sync:
                sync.maybe_push(st["it"], st["level"])

    checkpoint()
    if sync:
        log(event="final_backup_started", it=st["it"])
        sync.maybe_push(st["it"], st["level"], force=True)
        sync.wait()
    log(event="stopped", it=st["it"], level=st["level"])


if __name__ == "__main__":
    main()
