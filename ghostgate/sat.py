"""Can a trojan's trigger ever fire? A small exact circuit-SAT check.

A trojan is only real if some input makes its trigger take the firing value. "Fires on at most
EPS of random vectors" alone is not enough: a trigger built from rare conditions that contradict
each other (net A at its rare value forces net B away from its rare value) fires on 0% of inputs
and passes that rule, yet it is dead logic that can never do anything. Before this check, most
inserted trojans (baseline and learned) were dead. `can_fire` proves it either way: it
Tseitin-encodes the trigger's fan-in cone and runs DPLL with unit propagation (~1 ms per trojan).
Returns True (some input fires it), False (no input can), or None (gave up: treated as not live).
"""
from . import circuit as C


def _cone(c, t):
    seen, st = {t}, [t]
    while st:
        u = st.pop()
        for s in c.fanins[u]:
            if s not in seen:
                seen.add(s)
                st.append(s)
    return seen


def encode(c, t, value):
    """CNF clauses (lists of +/- variable ids) satisfiable iff node t can take `value`."""
    nodes = sorted(_cone(c, t))
    var = {u: i + 1 for i, u in enumerate(nodes)}
    nv = len(nodes)
    cl = []

    def new():
        nonlocal nv
        nv += 1
        return nv

    for u in nodes:
        ty, fi, o = c.types[u], [var[s] for s in c.fanins[u]], var[u]
        if ty == C.PI or not fi:
            continue
        if ty in (C.BUF, C.NOT):
            base = fi[0]
        else:
            base = new()
            if ty in (C.AND, C.NAND):
                cl += [[-base, a] for a in fi] + [[base] + [-a for a in fi]]
            elif ty in (C.OR, C.NOR):
                cl += [[base, -a] for a in fi] + [[-base] + fi]
            else:  # XOR / XNOR: chain of 2-input XORs
                acc = fi[0]
                for a in fi[1:]:
                    x = new()
                    cl += [[-x, acc, a], [-x, -acc, -a], [x, -acc, a], [x, acc, -a]]
                    acc = x
                cl += [[-base, acc], [base, -acc]]
        if ty in (C.NOT, C.NAND, C.NOR, C.XNOR):
            cl += [[o, base], [-o, -base]]
        else:
            cl += [[-o, base], [o, -base]]
    cl.append([var[t] if value else -var[t]])
    return cl


def solve(cl, limit=300000):
    occ = {}
    for i, c in enumerate(cl):
        for lit in c:
            occ.setdefault(lit, []).append(i)
    assign, steps = {}, [0]

    def val(lit):
        v = assign.get(abs(lit))
        return None if v is None else (v if lit > 0 else not v)

    def propagate(trail):
        q = list(trail)
        while q:
            lit = q.pop()
            steps[0] += 1
            if steps[0] > limit:
                raise TimeoutError
            for ci in occ.get(-lit, ()):
                unk, n_unk, sat = None, 0, False
                for x in cl[ci]:
                    vx = val(x)
                    if vx is True:
                        sat = True
                        break
                    if vx is None:
                        n_unk += 1
                        unk = x
                if sat:
                    continue
                if n_unk == 0:
                    return False
                if n_unk == 1:
                    assign[abs(unk)] = unk > 0
                    trail.append(unk)
                    q.append(unk)
        return True

    def dpll():
        best = None
        for c in cl:  # branch on a literal of the shortest unsatisfied clause
            if any(val(x) is True for x in c):
                continue
            u = [x for x in c if val(x) is None]
            if best is None or len(u) < len(best):
                best = u
                if len(best) <= 2:
                    break
        if best is None:
            return True
        for lit in (best[0], -best[0]):
            trail = [lit]
            assign[abs(lit)] = lit > 0
            if propagate(trail) and dpll():
                return True
            for x in trail:
                assign.pop(abs(x), None)
        return False

    units = [c[0] for c in cl if len(c) == 1]
    for u in units:
        if val(u) is False:
            return False
        assign[abs(u)] = u > 0
    try:
        return propagate(list(units)) and dpll()
    except (TimeoutError, RecursionError):
        return None


def can_fire(c, t, value, limit=300000):
    """True if some input sets node t to `value` (bool/0/1); False if none can; None if undecided."""
    return solve(encode(c, t, bool(value)), limit)
