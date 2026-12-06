"""Gate-level netlists: random generation, simulation, features, trojan insertion, .bench I/O."""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass

import numpy as np

PI, BUF, NOT, AND, OR, NAND, NOR, XOR, XNOR = range(9)
TYPE_NAMES = ["INPUT", "BUFF", "NOT", "AND", "OR", "NAND", "NOR", "XOR", "XNOR"]
NUM_TYPES = len(TYPE_NAMES)
NUM_FEATURES = NUM_TYPES + 8
N_TRIG_STYLES = 4     # AND chain | NOR pairs + AND tree | NAND/NOT chain | wide AND gates
N_PAYLOAD_STYLES = 5  # XOR flip | OR force-1 | AND-NOT force-0 | XNOR(v, ~t) flip | absorbed into existing gate
N_VECTORS = 4096

_GATE_P = {BUF: 0.02, NOT: 0.12, AND: 0.20, OR: 0.20, NAND: 0.16, NOR: 0.14, XOR: 0.10, XNOR: 0.06}


@dataclass
class Circuit:
    types: list
    fanins: list
    outputs: list
    labels: list = None   # 1 = trojan gate
    names: list = None

    def __post_init__(self):
        if self.labels is None:
            self.labels = [0] * len(self.types)

    @property
    def n(self):
        return len(self.types)

    def fanouts(self):
        fo = [[] for _ in range(self.n)]
        for g, fi in enumerate(self.fanins):
            for s in fi:
                fo[s].append(g)
        return fo

    def topo_order(self):
        indeg = [len(f) for f in self.fanins]
        fo = self.fanouts()
        stack = [i for i in range(self.n) if indeg[i] == 0]
        order = []
        while stack:
            u = stack.pop()
            order.append(u)
            for g in fo[u]:
                indeg[g] -= 1
                if indeg[g] == 0:
                    stack.append(g)
        if len(order) != self.n:
            raise ValueError("combinational loop in netlist")
        return order

    def edges(self):
        src, dst = [], []
        for g, fi in enumerate(self.fanins):
            for s in fi:
                src.append(s)
                dst.append(g)
        return np.asarray(src, np.int64), np.asarray(dst, np.int64)


def random_circuit(rng, n_inputs, n_gates, n_outputs=None):
    types, fanins = [PI] * n_inputs, [()] * n_inputs
    gtypes = list(_GATE_P)
    probs = np.array(list(_GATE_P.values()))
    probs /= probs.sum()
    for _ in range(n_gates):
        i = len(types)
        t = int(rng.choice(gtypes, p=probs))
        k = 1 if t in (BUF, NOT) else (2 if rng.random() < 0.8 else 3)
        chosen = set()
        while len(chosen) < min(k, i):
            if rng.random() < 0.7:  # locality bias -> deeper logic
                j = max(0, i - int(rng.geometric(0.08)))
            else:
                j = int(rng.integers(0, i))
            chosen.add(j)
        types.append(t)
        fanins.append(tuple(sorted(chosen)))
    c = Circuit(types, fanins, [])
    fo = c.fanouts()
    outs = [i for i in range(n_inputs, c.n) if not fo[i]]
    n_outputs = n_outputs or max(1, n_gates // 10)
    extra = [i for i in rng.permutation(np.arange(n_inputs, c.n)) if i not in set(outs)]
    outs += [int(i) for i in extra[: max(0, n_outputs - len(outs))]]
    c.outputs = sorted(set(outs))
    return c


def simulate(c, n_vectors=N_VECTORS, rng=None, inputs=None):
    """Random-vector logic simulation. Returns bool array (n_nodes, n_vectors).
    `inputs`: optional dict {node index: bool array} fixing primary-input values."""
    rng = rng if rng is not None else np.random.default_rng()
    vals = np.zeros((c.n, n_vectors), dtype=bool)
    for u in c.topo_order():
        t, fi = c.types[u], c.fanins[u]
        if t == PI or not fi:
            vals[u] = inputs[u] if inputs is not None and u in inputs else rng.random(n_vectors) < 0.5
            continue
        ins = vals[list(fi)]
        if t in (BUF, NOT):
            v = ins[0]
        elif t in (AND, NAND):
            v = ins.all(0)
        elif t in (OR, NOR):
            v = ins.any(0)
        else:
            v = np.logical_xor.reduce(ins, 0)
        if t in (NOT, NAND, NOR, XNOR):
            v = ~v
        vals[u] = v
    return vals


def features(c, vals):
    p1 = vals.mean(1)
    rare = np.minimum(p1, 1 - p1)
    order = c.topo_order()
    fo = c.fanouts()
    depth = np.zeros(c.n)
    for u in order:
        if c.fanins[u]:
            depth[u] = 1 + max(depth[s] for s in c.fanins[u])
    rdepth = np.zeros(c.n)
    for u in reversed(order):
        if fo[u]:
            rdepth[u] = 1 + max(rdepth[g] for g in fo[u])
    is_out = np.zeros(c.n)
    is_out[c.outputs] = 1
    x = np.zeros((c.n, NUM_FEATURES), np.float32)
    x[np.arange(c.n), c.types] = 1
    b = NUM_TYPES
    x[:, b + 0] = [len(f) / 4 for f in c.fanins]
    x[:, b + 1] = np.log1p([len(f) for f in fo]) / 3
    x[:, b + 2] = p1
    x[:, b + 3] = rare * 2
    x[:, b + 4] = -np.log10(np.maximum(rare, 1.0 / vals.shape[1])) / 4
    x[:, b + 5] = depth / max(depth.max(), 1)
    x[:, b + 6] = rdepth / max(rdepth.max(), 1)
    x[:, b + 7] = is_out
    return x


def fanout_cone(c, v, fo=None):
    fo = fo or c.fanouts()
    seen = {v}
    q = deque([v])
    while q:
        u = q.popleft()
        for g in fo[u]:
            if g not in seen:
                seen.add(g)
                q.append(g)
    return seen


def victim_candidates(c, fo=None):
    fo = fo or c.fanouts()
    outs = set(c.outputs)
    return np.array([c.types[i] != PI and (len(fo[i]) > 0 or i in outs) for i in range(c.n)])


_NEGATE = {AND: NAND, NAND: AND, OR: NOR, NOR: OR, XOR: XNOR, XNOR: XOR, BUF: NOT, NOT: BUF}


def insert_trojan(c, victim, triggers, trig_style, payload_style, p1):
    """Insert a rare-trigger trojan.
    Returns (new circuit, trigger node, value the trigger node takes when the trojan fires)."""
    types, fanins, labels = list(c.types), list(c.fanins), list(c.labels)
    n0 = c.n

    def add(t, fi):
        types.append(t)
        fanins.append(tuple(fi))
        labels.append(1)
        return len(types) - 1

    rv = [1 if p1[t] < 0.5 else 0 for t in triggers]  # the rare value of each net
    lit = lambda t, r: t if r == 1 else add(NOT, [t])      # 1 when net takes rare value
    nlit = lambda t, r: add(NOT, [t]) if r == 1 else t     # 0 when net takes rare value
    pairs = list(zip(triggers, rv))

    if trig_style == 0:      # AND chain
        acc = lit(*pairs[0])
        for t, r in pairs[1:]:
            acc = add(AND, [acc, lit(t, r)])
    elif trig_style == 1:    # NOR of complements in pairs, then AND tree
        level = []
        for i in range(0, len(pairs) - 1, 2):
            level.append(add(NOR, [nlit(*pairs[i]), nlit(*pairs[i + 1])]))
        if len(pairs) % 2:
            level.append(lit(*pairs[-1]))
        while len(level) > 1:
            nxt = [add(AND, [level[i], level[i + 1]]) for i in range(0, len(level) - 1, 2)]
            if len(level) % 2:
                nxt.append(level[-1])
            level = nxt
        acc = level[0]
    elif trig_style == 2:    # NAND + NOT chain
        acc = lit(*pairs[0])
        for t, r in pairs[1:]:
            acc = add(NOT, [add(NAND, [acc, lit(t, r)])])
    else:                    # wide AND gates (<=3 inputs each, like ordinary gates in the design)
        ls = [lit(t, r) for t, r in pairs]
        while len(ls) > 1:
            ls = [add(AND, ls[i:i + 3]) if len(ls[i:i + 3]) > 1 else ls[i] for i in range(0, len(ls), 3)]
        acc = ls[0]
    trig, active = acc, 1

    if payload_style == 4:
        # Absorbed payload: no new payload gate. Corrupt one existing consumer of the victim by
        # giving it one more input (it stays a <=3-input gate, like the rest of the design).
        consumers = [g for g in range(n0) if victim in fanins[g] and len(fanins[g]) < 3]
        if consumers:
            g = consumers[0]
            t = types[g]
            if t in (AND, NAND):  # needs the complement of the trigger: flip the trigger's last gate for free
                if types[trig] == NOT and trig == len(types) - 1:
                    inner = fanins[trig][0]
                    types.pop(); fanins.pop(); labels.pop()
                    trig = inner
                else:
                    types[trig] = _NEGATE[types[trig]]
                active = 0
            elif t == BUF:
                types[g] = OR
            elif t == NOT:
                types[g] = NOR
            fanins[g] = fanins[g] + (trig,)
            labels[g] = 1
            return Circuit(types, fanins, list(c.outputs), labels), trig, active
        payload_style = 0  # no consumer can absorb it: fall back to an XOR payload

    if payload_style == 0:
        pay = add(XOR, [victim, trig])
    elif payload_style == 1:
        pay = add(OR, [victim, trig])
    elif payload_style == 2:
        pay = add(AND, [victim, add(NOT, [trig])])
    else:
        pay = add(XNOR, [victim, add(NOT, [trig])])

    for g in range(n0):  # rewire the victim's original consumers to the payload
        if victim in fanins[g]:
            fanins[g] = tuple(pay if s == victim else s for s in fanins[g])
    outputs = [pay if o == victim else o for o in c.outputs]
    return Circuit(types, fanins, outputs, labels), trig, active


def is_live(tc, trig, active, tv, eps):
    """A real trojan: its trigger is rare (fires on <= eps of random vectors) AND can fire at all
    (proved by ghostgate.sat). Rare-but-impossible triggers are dead logic, not trojans."""
    from .sat import can_fire
    return (tv[trig] == active).mean() <= eps and can_fire(tc, trig, active) is True


def random_trojan(rng, c, vals, eps, stealthy=False, tries=40, camo=False):
    """Baseline (non-learned) trojan inserter. Returns (circuit, vals) or None.
    stealthy: many moderately-rare trigger nets. camo: few very rare nets, <=3-input gates,
    payload absorbed into an existing gate (smallest possible footprint).

    Live by construction: one simulated input vector is picked as a witness, and trigger nets are
    only chosen among nets sitting at their rare value on that vector, so the trigger provably fires
    there. (Choosing rare nets independently mostly gave triggers that could never fire.)"""
    p1 = vals.mean(1)
    rare = np.minimum(p1, 1 - p1)
    at_rare = vals == (p1 < 0.5)[:, None]  # [net, vector]: net sits at its rare value
    fo = c.fanouts()
    victims = np.flatnonzero(victim_candidates(c, fo))

    def witness_pick(pool, k, weight=None):
        cols = np.flatnonzero(at_rare[pool].sum(0) >= k)  # vectors where >= k pool nets are rare at once
        if not len(cols):
            return None
        cand = pool[at_rare[pool, int(rng.choice(cols))]]
        p = None if weight is None else weight(cand) / weight(cand).sum()
        return rng.choice(cand, size=k, replace=False, p=p)

    for _ in range(tries):
        v = int(rng.choice(victims))
        cone = fanout_cone(c, v, fo)
        allowed = np.array([i for i in range(c.n) if i not in cone])
        if camo:
            ok = allowed[p1[allowed] < 0.5]  # rare value 1 -> no inverters needed
            k = int(rng.integers(2, 6))
            if len(ok) < k:
                continue
            trig = witness_pick(ok[np.argsort(p1[ok])][: 4 * k], k)
            ts, ps = 3, 4
        elif stealthy:  # many moderately-rare nets: no single net looks suspicious
            k = int(rng.integers(5, 9))
            if len(allowed) < k:
                continue
            trig = witness_pick(allowed[np.argsort(np.abs(rare[allowed] - 0.25))][: 3 * k], k)
            ts, ps = int(rng.integers(N_TRIG_STYLES)), int(rng.integers(4))
        else:
            k = int(rng.integers(3, 9))
            if len(allowed) < k:
                continue
            trig = witness_pick(allowed, k, weight=lambda n: 0.55 - rare[n])
            ts, ps = int(rng.integers(N_TRIG_STYLES)), int(rng.integers(4))  # classic payloads only
        if trig is None:
            continue
        tc, t, act = insert_trojan(c, v, [int(i) for i in trig], ts, ps, p1)
        tv = simulate(tc, rng=rng)
        if is_live(tc, t, act, tv, eps):
            return tc, tv
    return None


# ---------------------------------------------------------------- .bench I/O (ISCAS format)
def to_bench(c):
    nm = (lambda i: c.names[i]) if c.names else (lambda i: f"n{i}")
    lines = [f"INPUT({nm(i)})" for i in range(c.n) if c.types[i] == PI]
    lines += [f"OUTPUT({nm(o)})" for o in c.outputs]
    for i in range(c.n):
        if c.types[i] != PI:
            tag = "  # trojan" if c.labels[i] else ""
            lines.append(f"{nm(i)} = {TYPE_NAMES[c.types[i]]}({', '.join(nm(s) for s in c.fanins[i])}){tag}")
    return "\n".join(lines) + "\n"


_GATE_MAP = {"AND": AND, "OR": OR, "NAND": NAND, "NOR": NOR, "XOR": XOR, "XNOR": XNOR,
             "NOT": NOT, "INV": NOT, "BUF": BUF, "BUFF": BUF}


def parse_bench(text):
    """Parse ISCAS-85/89 .bench. DFFs are cut: Q becomes a pseudo-input, D a pseudo-output."""
    ids, types, fanins, outs = {}, [], [], []

    def nid(name):
        if name not in ids:
            ids[name] = len(types)
            types.append(PI)
            fanins.append(())
        return ids[name]

    for raw in text.splitlines():
        line = raw.split("#")[0].strip()
        if not line:
            continue
        if m := re.fullmatch(r"INPUT\s*\(\s*(\S+?)\s*\)", line, re.I):
            types[nid(m[1])] = PI
        elif m := re.fullmatch(r"OUTPUT\s*\(\s*(\S+?)\s*\)", line, re.I):
            outs.append(m[1])
        elif m := re.fullmatch(r"(\S+)\s*=\s*(\w+)\s*\((.*)\)", line):
            out, gate, args = m[1], m[2].upper(), [a.strip() for a in m[3].split(",") if a.strip()]
            o = nid(out)
            if gate == "DFF":
                types[o] = PI
                outs.append(args[0])
                nid(args[0])
                continue
            if gate not in _GATE_MAP:
                raise ValueError(f"unsupported gate {gate!r} in: {raw}")
            types[o] = _GATE_MAP[gate]
            fanins[o] = tuple(nid(a) for a in args)
        else:
            raise ValueError(f"cannot parse line: {raw}")
    names = [None] * len(ids)
    for k, v in ids.items():
        names[v] = k
    return Circuit(types, fanins, sorted({ids[o] for o in outs if o in ids}), names=names)
