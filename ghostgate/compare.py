"""Head-to-head comparison of trained detectors (GNN, CNN, RNN, ...) on identical exams.

    python -m ghostgate.compare --level 4 gnn=runs/default/best.pt cnn=PATH/best.pt rnn=PATH/best.pt
    python -m ghostgate.compare --level 4 gnn=... cnn=... --attackers gnn=... cnn=... rnn=...

Every detector sees exactly the same circuits. Results are split by area:
  clean     -> false-alarm rate (lower is better)
  random / stealthy / camo -> catch rate and gate-level F1 (higher is better)
  attacker:<name> -> catch rate on trojans made by that run's trained attacker (cross-play)
plus speed (ms per circuit) and model size. The detector code for each checkpoint must be
importable (pip install the CNN / RNN repos, or run from their folders).
"""
import argparse
import importlib
import json
import time

import numpy as np
import torch

from . import circuit as C
from .models import Attacker
from .selfplay import EPS, attack, benchmark_kinds, collate, graph_max, make_benchmark


def load_detector(path):
    ck = torch.load(path, weights_only=False)
    spec = ck.get("det_spec") or {"class": "ghostgate.models:Detector",
                                  "config": dict(in_dim=C.NUM_FEATURES, hid=ck["args"]["hid"], layers=6)}
    mod, name = spec["class"].split(":")
    det = getattr(importlib.import_module(mod), name)(**spec["config"])
    det.load_state_dict(ck["det"])
    det.eval()
    det.threshold = float(ck.get("threshold", 0.0))  # calibrated logit cutoff (0.0 = plain 0.5 probability)
    return det, ck


def load_attacker(path):
    ck = torch.load(path, weights_only=False)
    a = ck["args"]
    att = Attacker(C.NUM_FEATURES, a.get("att_hid", a["hid"]), a.get("att_layers", 4))
    att.load_state_dict(ck["att"])  # raises for pre-v2 attackers (different payload styles)
    att.eval()
    return att


@torch.no_grad()
def score(det, gs, chunk=32):
    """Per-circuit max score, plus node-level (tp, fp, fn) on trojan circuits; and seconds taken."""
    t0, gmax, tp = time.time(), [], np.zeros(3)
    for i in range(0, len(gs), chunk):
        b = collate(gs[i:i + chunk])
        p = torch.sigmoid(det(b["x"], b["src"], b["dst"], b["batch"]) - getattr(det, "threshold", 0.0))
        gmax += graph_max(p, b["batch"], b["B"]).tolist()
        on = b["troj"][b["batch"]] == 1
        pred, y = (p > 0.5) & on, b["y"] == 1
        tp += [(pred & y).sum(), (pred & ~y).sum(), (~pred & y & on).sum()]
    return np.array(gmax), tp, time.time() - t0


def area_metrics(gmax, tp, trojan):
    if not trojan:
        return {"false_alarm": float((gmax > 0.5).mean())}
    prec, rec = tp[0] / max(tp[0] + tp[1], 1), tp[0] / max(tp[0] + tp[2], 1)
    return {"caught": float((gmax > 0.5).mean()), "gate_f1": float(2 * prec * rec / max(prec + rec, 1e-9))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("detectors", nargs="+", help="name=checkpoint.pt")
    ap.add_argument("--level", type=int, default=4, help="difficulty level of the exam circuits")
    ap.add_argument("--attackers", nargs="*", default=[], help="name=checkpoint.pt whose attacker makes extra trojans")
    ap.add_argument("--n-attack", type=int, default=100, help="trojans per attacker")
    ap.add_argument("--json", help="also write results here")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)

    dets = {}
    for spec in a.detectors:
        name, path = spec.split("=", 1)
        dets[name], ck = load_detector(path)
        print(f"{name:>8}: {type(dets[name]).__name__}, {sum(p.numel() for p in dets[name].parameters()):,} params, "
              f"trained to iteration {ck['state']['it']}, level {ck['state']['level']}, cutoff logit {dets[name].threshold:+.2f}")

    print(f"building level-{a.level} exam ...", flush=True)
    bench, kinds = make_benchmark(a.level), np.array(benchmark_kinds())
    areas = {k: [g for g, kk in zip(bench, kinds) if kk == k] for k in ("clean", "random", "stealthy", "camo")}
    for spec in a.attackers:
        name, path = spec.split("=", 1)
        try:
            att = load_attacker(path)
        except (RuntimeError, KeyError) as e:
            print(f"skipping attacker {name}: incompatible checkpoint ({str(e)[:80]})")
            continue
        rng, gs = np.random.default_rng(777), []
        torch.manual_seed(777)
        with torch.no_grad():
            while len(gs) < a.n_attack:
                r = attack(att, rng, a.level)
                if r["g"] is not None and r["rate"] <= EPS:
                    gs.append(r["g"])
        areas[f"attacker:{name}"] = gs

    res = {n: {} for n in dets}
    for n, det in dets.items():
        total_t, total_n = 0.0, 0
        for area, gs in areas.items():
            gmax, tp, dt = score(det, gs)
            res[n][area] = area_metrics(gmax, tp, area != "clean")
            total_t, total_n = total_t + dt, total_n + len(gs)
        res[n]["ms_per_circuit"] = 1000 * total_t / max(total_n, 1)

    names = list(dets)
    print(f"\nLevel {a.level} exam, {sum(len(g) for g in areas.values())} circuits. Best in each row marked *\n")
    print(f"{'area':<22}{'metric':<13}" + "".join(f"{n:>12}" for n in names))
    for area in areas:
        for metric in res[names[0]][area]:
            vals = [res[n][area][metric] for n in names]
            best = min(vals) if metric == "false_alarm" else max(vals)
            cells = "".join(f"{v:>11.3f}{'*' if v == best and len(names) > 1 else ' '}" for v in vals)
            print(f"{area:<22}{metric:<13}{cells}")
    vals = [res[n]["ms_per_circuit"] for n in names]
    print(f"{'speed':<22}{'ms/circuit':<13}" + "".join(f"{v:>11.1f}{'*' if v == min(vals) and len(names) > 1 else ' '}"
                                                        for v in vals))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(level=a.level, results=res), f, indent=1)


if __name__ == "__main__":
    main()
