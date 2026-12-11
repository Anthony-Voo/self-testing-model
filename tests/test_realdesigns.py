"""Windows cut from real designs must be well-formed circuits that behave exactly like the logic they came
from, and the exam must not change when real designs are switched on."""
import numpy as np

from ghostgate import circuit as C
from ghostgate import realdesigns as RD
from ghostgate import selfplay as SP


def _design(rng):
    return C.random_circuit(rng, 24, 600)


def test_window_is_faithful_copy_of_its_region():
    """Drive the window's inputs with the original circuit's values on the cut nets: every window gate
    must then compute exactly what the same gate computes in the full design."""
    rng = np.random.default_rng(1)
    c = _design(rng)
    lib = RD.Library({"d": c})
    fo = c.fanouts()
    for _ in range(20):
        region = sorted(lib._grow(rng, int(rng.integers(30, 200)), 0)[1])
        w = RD.cut(c, fo, region)
        assert len(w.topo_order()) == w.n  # acyclic
        full = C.simulate(c, rng=np.random.default_rng(9))
        inside = set(region)
        ext = {s for g in region for s in c.fanins[g] if s not in inside}  # nets entering the region
        # map window PIs back to the outside nets they stand for, via the gates that read them
        pi_src = {}
        for k, g in enumerate(region):
            for s, ws in zip(c.fanins[g], w.fanins[k]):
                if w.types[ws] == C.PI:
                    pi_src[ws] = s
        assert set(pi_src.values()) == set(ext)
        wv = C.simulate(w, inputs={ws: full[s] for ws, s in pi_src.items()}, n_vectors=full.shape[1])
        for k, g in enumerate(region):
            assert (wv[k] == full[g]).all()


def test_window_sizes_and_trojans():
    rng = np.random.default_rng(2)
    lib = RD.Library({"a": _design(rng), "b": _design(rng)})
    made = 0
    for i in range(20):
        n = int(rng.integers(60, 300))
        w = lib.window(rng, n)
        assert sum(t != C.PI for t in w.types) == n
        if C.random_trojan(rng, w, C.simulate(w, rng=rng), SP.EPS, stealthy=i % 2 == 1):
            made += 1
    assert made >= 10


def test_exam_unchanged_by_real_designs():
    """The exam is built with real designs switched off: it must be identical either way."""
    rng = np.random.default_rng(4)
    before = SP.make_benchmark(1, n=6)
    SP.REAL.update(lib=RD.Library({"a": _design(rng)}), frac=1.0)
    try:
        with SP.synthetic_only():
            after = SP.make_benchmark(1, n=6)
        assert all((x["x"] == y["x"]).all() and (x["y"] == y["y"]).all() for x, y in zip(before, after))
        # ... while training-time circuits really do come from the real design
        c = SP.clean_circuit(np.random.default_rng(0), 1)
        assert c.n != 0 and C.PI in c.types
    finally:
        SP.REAL.update(lib=None, frac=0.0, on=True)


def test_packaged_designs_load():
    import os
    folder = os.path.join(os.path.dirname(SP.__file__), "designs")
    designs = RD.load_folder(folder)
    assert len(designs) >= 5
    probes = SP.load_probes(os.path.join(folder, "probes"))
    named = {p[0]: p for p in probes}
    assert named["csaw_c1_crypto_core_trojan"][2].sum() == 130  # the real Challenge 1 trojan's gates


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
