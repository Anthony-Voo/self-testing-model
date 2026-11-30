"""Functional checks for trojan insertion: dormant = identical, triggered = can differ."""
import numpy as np

from ghostgate import circuit as C


def check(seed, trig_style, payload_style):
    rng = np.random.default_rng(seed)
    c = C.random_circuit(rng, 12, 80)
    vals = C.simulate(c, rng=rng)
    p1 = vals.mean(1)
    fo = c.fanouts()
    victims = np.flatnonzero(C.victim_candidates(c, fo))
    v = int(rng.choice(victims))
    cone = C.fanout_cone(c, v, fo)
    allowed = [i for i in range(c.n) if i not in cone]
    trig = [int(i) for i in rng.choice(allowed, size=3, replace=False)]
    tc, t, act = C.insert_trojan(c, v, trig, trig_style, payload_style, p1)
    tc.topo_order()  # no combinational loop
    assert max(len(f) for f in tc.fanins) <= 3 or payload_style != 4
    n_pi = [i for i in range(c.n) if c.types[i] == C.PI]
    ins = {i: rng.random(4096) < 0.5 for i in n_pi}
    a, b = C.simulate(c, inputs=ins), C.simulate(tc, inputs=ins)
    # the trigger must equal "all trigger nets at their rare value"
    rare = np.ones(4096, bool)
    for n in trig:
        rare &= a[n] == (p1[n] < 0.5)
    fired = b[t] == act
    assert (fired == rare).all(), (trig_style, payload_style)
    dormant = ~fired
    assert (a[c.outputs][:, dormant] == b[tc.outputs][:, dormant]).all(), (trig_style, payload_style)
    return bool((a[c.outputs][:, fired] != b[tc.outputs][:, fired]).any())


def test_all_styles():
    for ts in range(C.N_TRIG_STYLES):
        for ps in range(C.N_PAYLOAD_STYLES):
            changed = sum(check(s, ts, ps) for s in range(25))
            assert changed > 0, f"trojan never changed outputs for styles {ts},{ps}"


def test_camo_baseline():
    rng = np.random.default_rng(1)
    made = 0
    for _ in range(10):
        c = C.random_circuit(rng, 32, 400)
        r = C.random_trojan(rng, c, C.simulate(c, rng=rng), 1e-3, camo=True)
        if r:
            made += 1
            assert sum(r[0].labels) <= 6
    assert made >= 5


if __name__ == "__main__":
    test_all_styles(); test_camo_baseline(); print("all trojan tests passed")
