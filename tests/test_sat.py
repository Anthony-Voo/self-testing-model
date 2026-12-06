"""The liveness check must agree with brute force, and every baseline trojan must be able to fire."""
import numpy as np

from ghostgate import circuit as C
from ghostgate.sat import can_fire


def brute(c, t, value):
    pis = [i for i in range(c.n) if c.types[i] == C.PI]
    idx = np.arange(1 << len(pis))
    v = C.simulate(c, n_vectors=len(idx), inputs={p: ((idx >> j) & 1).astype(bool) for j, p in enumerate(pis)})
    return bool((v[t] == value).any())


def test_solver_matches_brute_force():
    rng = np.random.default_rng(3)
    for _ in range(200):
        c = C.random_circuit(rng, int(rng.integers(3, 10)), int(rng.integers(5, 50)))
        t = int(rng.integers(c.n))
        for value in (0, 1):
            assert can_fire(c, t, value) == brute(c, t, value)


def test_contradiction_is_dead():
    # t = AND(a, NOT a) can never be 1
    c = C.Circuit([C.PI, C.NOT, C.AND], [(), (0,), (0, 1)], [2])
    assert can_fire(c, 2, 1) is False
    assert can_fire(c, 2, 0) is True


def test_baseline_trojans_are_live():
    rng = np.random.default_rng(5)
    for kind in ("random", "stealthy", "camo"):
        made = 0
        while made < 5:
            c = C.random_circuit(rng, 14, 120)
            r = C.random_trojan(rng, c, C.simulate(c, rng=rng), 1e-3, stealthy=kind == "stealthy", camo=kind == "camo")
            if r is None:
                continue
            tc, tv = r
            trig = [i for i in range(c.n, tc.n) if tc.labels[i]]
            # some trojan gate can take a value that corrupts the victim: the whole trojan is not constant
            assert any(can_fire(tc, g, 1) and can_fire(tc, g, 0) for g in trig), kind
            made += 1
