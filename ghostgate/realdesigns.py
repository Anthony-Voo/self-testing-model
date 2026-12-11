"""Training circuits cut out of real hardware designs.

The detectors learned only from random synthetic circuits, and on real designs they flag hundreds of
clean gates: on the CSAW'26 Challenge 2 Ascon engine the GNN, CNN and RNN each flagged ~300 clean
gates, and on the Challenge 1 crypto core the CNN and RNN flagged ~20% of all gates. Real logic --
S-box ROMs, adders, multipliers, FSMs, arbiters -- just looks different from random gates.

This module turns a folder of real gate-level netlists (.bench, optionally .bench.gz) into an
endless supply of training circuits: each one is a random connected window of a real design, sized
to the current difficulty level. Nets that cross the window's edge become its inputs and outputs,
the same way ghostgate.circuit.parse_bench cuts flip-flops. Trojans are then inserted into these
windows exactly as into synthetic circuits (baseline trojans, the attackers, cross-play), so the
detectors see real-looking logic both with and without trojans.

Designs whose file name starts with a held-out prefix are never used for training; they are kept
for an honest test on hardware the detectors have never seen (see selfplay.real_eval).
"""
import gzip
import os

import numpy as np

from . import circuit as C

FORWARD = 0.25  # chance a grown gate also pulls in the gates that read it (else only its inputs)


def read_bench(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return C.parse_bench(f.read())


def design_name(fname):
    for ext in (".bench.gz", ".bench"):
        if fname.endswith(ext):
            return fname[: -len(ext)]
    return None


def load_folder(path, skip_prefixes=()):
    """{name: Circuit} for every .bench / .bench.gz directly in `path`, except held-out ones."""
    out = {}
    if not path or not os.path.isdir(path):
        return out
    for f in sorted(os.listdir(path)):
        name = design_name(f)
        if name is None or any(name.startswith(p) for p in skip_prefixes if p):
            continue
        out[name] = read_bench(os.path.join(path, f))
    return out


class Library:
    """Real designs to cut training windows from."""

    def __init__(self, designs):
        self.names, self.designs, self.fo, self.gates = [], [], [], []
        for name, c in designs.items():
            gates = np.array([i for i in range(c.n) if c.types[i] != C.PI])
            if len(gates) < 20:
                continue
            self.names.append(name)
            self.designs.append(c)
            self.fo.append(c.fanouts())
            self.gates.append(gates)
        # pick designs ~ sqrt(size): big designs offer more distinct windows, but small ones still show up
        w = np.sqrt([len(g) for g in self.gates]) if self.gates else np.zeros(0)
        self.p = w / w.sum() if len(w) else w

    def __len__(self):
        return len(self.designs)

    def window(self, rng, n_gates, which=None, tries=10):
        """A connected window of about n_gates gates from a random design (or design index `which`).
        Windows that come out under half the requested size (the seed sat in a small isolated piece of
        logic) are retried, a few times, from another seed."""
        best = None
        for _ in range(tries):
            region = self._grow(rng, n_gates, which)
            if best is None or len(region[1]) > len(best[1]):
                best = region
            if len(best[1]) >= n_gates // 2:
                break
        d, region = best
        return cut(self.designs[d], self.fo[d], sorted(region))

    def _grow(self, rng, n_gates, which):
        d = int(rng.choice(len(self.designs), p=self.p)) if which is None else which
        c, fo, gates = self.designs[d], self.fo[d], self.gates[d]
        seed = int(rng.choice(gates))
        region, frontier = {seed}, [seed]
        # grow a blob from the seed. Mostly backwards into the logic that DRIVES the region, so a window
        # resembles a real block (its own input logic included) instead of a thin slice whose every wire
        # is cut; sometimes forwards into the gates that read it.
        forward_only = False  # set once backward growth has run dry: then always take readers too
        while len(region) < n_gates:
            if not frontier:
                if forward_only:
                    break  # the whole connected piece is already in: window stays smaller
                forward_only = True
                frontier = list(region)
                continue
            u = frontier.pop(int(rng.integers(len(frontier))))
            nbrs = list(c.fanins[u])
            if forward_only or rng.random() < FORWARD:
                nbrs += fo[u]
            for v in nbrs:
                if v not in region and c.types[v] != C.PI:
                    region.add(v)
                    frontier.append(v)
                    if len(region) >= n_gates:
                        break
        return d, region


def cut(c, fo, region):
    """Sub-circuit on `region` (gate indices of c). Nets entering it become primary inputs; gates whose
    value leaves it (read outside, or a design output, or read by nothing) become outputs."""
    inside = set(region)
    types, fanins, idx = [], [], {}
    for g in region:
        idx[g] = len(types)
        types.append(c.types[g])
        fanins.append(None)
    ext = {}  # outside net -> new primary input

    def src(s):
        if s in inside:
            return idx[s]
        if s not in ext:
            ext[s] = len(types)
            types.append(C.PI)
            fanins.append(())
        return ext[s]

    for g in region:
        fanins[idx[g]] = tuple(src(s) for s in c.fanins[g])
    outs = set(c.outputs)
    outputs = [idx[g] for g in region
               if g in outs or not fo[g] or any(r not in inside for r in fo[g])]
    if not outputs:
        outputs = [idx[region[-1]]]
    return C.Circuit(types, fanins, outputs)
