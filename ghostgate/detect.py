"""Scan a .bench netlist with a trained detector (GNN, CNN or RNN) and rank suspicious gates.

    python -m ghostgate.detect runs/default/best.pt my_design.bench [--top 20]
"""
import argparse

import numpy as np
import torch

from . import circuit as C
from .compare import load_detector


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("bench")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args(argv)
    det, _ = load_detector(a.checkpoint)  # GNN, CNN or RNN: whatever trained this checkpoint
    c = C.parse_bench(open(a.bench).read())
    vals = C.simulate(c, rng=np.random.default_rng(0))
    src, dst = c.edges()
    with torch.no_grad():
        # scores are shifted by the model's calibrated cutoff, so 0.5 is always the decision line
        p = torch.sigmoid(det(torch.from_numpy(C.features(c, vals)), torch.from_numpy(src),
                              torch.from_numpy(dst)) - det.threshold).numpy()
    verdict = "TROJAN SUSPECTED" if p.max() > a.threshold else "no trojan detected"
    print(f"{a.bench}: {c.n} nodes, max score {p.max():.4f} -> {verdict}")
    nm = c.names or [f"n{i}" for i in range(c.n)]
    for i in np.argsort(-p)[: a.top]:
        print(f"  {p[i]:.4f}  {nm[i]:<20} {C.TYPE_NAMES[c.types[i]]}({', '.join(nm[s] for s in c.fanins[i])})")


if __name__ == "__main__":
    main()
