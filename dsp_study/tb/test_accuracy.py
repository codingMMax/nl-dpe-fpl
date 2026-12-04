#!/usr/bin/env python3
"""test_accuracy.py: the checks of accuracy.py (exp.md D43). Each quantization point at its limits; with each point
exact, the dataflows of dpe, dsp_draft and hybrid_draft give the float64 attention of their 8-bit inputs (also at
extreme scores and with zero operands); the full softmax gives ref.core bit for bit and has the temperature of the
truth; the calibration; the breakdown, the ground truth and the metrics.
Run: python3 tb/test_accuracy.py  (one line per test, exit 1 on a failure)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent))
import accuracy as A  # noqa: E402
import ref as fp  # noqa: E402  (dsp/full_precision/ref.py, on the path of accuracy.py)

N, DM, D = 64, 192, 32          # d_model > 128: two crossbars of 128 rows; 64 keys: 4 blocks of 16, 2 of 32


def exact(att):
    """The head with each point exact and no saturation of the score feed."""
    for p in att.points():
        p.exact = True
    att.softmax.feed = None
    return att


def heads(w):
    """The heads of the RTL's dataflow with ACAM or CLB tables (not the full heads), at two crossbar sizes."""
    return {"dpe 128x64": A.dpe(w, 128, 64), "dpe 512x256": A.dpe(w, 512, 256), "dsp-draft": A.dsp_draft(w),
            "hybrid-draft 128x64": A.hybrid_draft(w, 128, 64), "hybrid-draft 512x256": A.hybrid_draft(w, 512, 256)}


def t_q8():
    s = 2 / 127
    assert np.allclose(A.q8(np.array([[-2.0, 0.5, 1.0]])), np.array([[-127, 32, 64]]) * s)     # 31.75 -> 32, 63.5 -> 64
    assert not A.q8(np.zeros((2, 3))).any()                                                  # all zero: no division by 0


def t_adc():
    a = A.Adc()
    assert np.allclose(a(np.array([0.1, -1.0, 0.5, 0.004])), np.array([13, -127, 64, 1]) / 127)  # 63.5 -> 64 (half up)
    a.calibrate = False
    assert np.allclose(a(np.array([2.0, -3.0])), [1.0, -1.0])                                 # the range stays: saturation
    assert not A.Adc()(np.zeros(4)).any()


def t_shift():
    s = A.Shift(8)
    assert s(np.array([100.0, -300.0, 5.5, -0.5, 6.0, -6.0])).tolist() == [100.0, -300.0, 4.0, 0.0, 8.0, -4.0]  # half up
    assert s.step == 4
    assert A.Shift(8)(np.array([254.0, 1.0])).tolist() == [254.0, 2.0]                      # 254 = 127 * 2: step 2
    u = A.Shift(7, signed=False)
    assert u(np.array([127.0, -5.0, 3.0])).tolist() == [127.0, 0.0, 3.0] and u.step == 1
    s.calibrate = False
    assert s(np.array([1e6, -1e6])).tolist() == [508.0, -508.0]                              # the step stays: saturation
    assert A.Shift(8)(np.zeros(3)).tolist() == [0.0, 0.0, 0.0]


def t_row_shift():
    v, st = A.RowShift(7, signed=False)(np.array([1.0, 2048.0, 100.0, 0.0]))
    assert v.tolist() == [1.0, 2048.0, 100.0, 0.0] and st.tolist() == [1 / 64, 32.0, 1.0, 1.0]
    assert np.all((v[:3] / st[:3] >= 64) & (v[:3] / st[:3] <= 127))                          # the top bit of each row is set
    v, st = A.RowShift(8)(np.array([[1.0, -3.0], [0.1, 0.05], [0.0, 0.0]]))
    assert np.allclose(v, [[1.0, -3.0], [102 / 1024, 51 / 1024], [0.0, 0.0]]) and st.shape == (3, 1)
    v, _ = A.RowShift(7, signed=False)(np.array([127.5, 64.4]))                              # step 2 and 1: half up
    assert v.tolist() == [128.0, 64.0]


def t_exp():
    e = A.Exp()
    x = np.array([0.0, -1.0, -10.0, -np.inf, math.log(1 / 510) - 1e-9, math.log(1 / 510) + 1e-9])
    assert np.allclose(e(x) * 255, [255, 94, 0, 0, 0, 1])                                     # flush below half a step
    e2 = A.Exp()
    assert np.isclose(e2(np.array([math.log(3)])), 191 * 4 / 255)                            # k = 2: 3 <= 4
    e2.calibrate = False
    assert np.isclose(e2(np.array([math.log(100)])), 4.0)                                    # the range stays: saturation
    e2.exact = True
    assert np.isclose(e2(np.array([math.log(100)])), 100)


def t_log():
    L, m = A.Log(), np.arange(1, 128)
    y = L(m * 0.5, 0.5)
    assert np.abs(y - np.log(m)).max() <= A.LOG_STEP / 2 + 1e-12 and y[0] == 0 and np.isclose(y[-1], math.log(127))
    assert L(np.array([0.0, -1.5]), 0.5)[0] == -np.inf and L(np.array([-1.5]), 0.5) == L(np.array([1.5]), 0.5)
    L.exact = True
    assert np.allclose(L(m * 0.5, 0.5), np.log(m))


def t_dataflows_are_attention():
    # each point exact: the head is the float64 attention of its 8-bit X and weights (crossbar tiles, log-domain
    # products with signs, the online softmax and its carries, the row shifts, the epilogue)
    for n in (N, 40):                                   # 40 keys: a last block of 8 keys (as the 197 keys of DeiT)
        X, w = A.data(n, DM, D, 5)
        want = A.truth(A.q8(X), {k: A.q8(v) for k, v in w.items()})
        for name, att in heads(w).items():
            t = exact(att).trace(X)
            for k in "QKVSOY":
                assert np.allclose(t[k], want[k], rtol=1e-9, atol=1e-12), (name, n, k)


def t_softmax_at_extreme_scores():
    # one key far above the others, equal scores, opposite rows; zero values in V: exact, the softmax of the scores
    rng = np.random.default_rng(3)
    V = rng.integers(-127, 128, (N, D)).astype(float)
    V[:, 0] = 0
    S = np.zeros((N, N))
    S[0] = rng.normal(0, 1, N) * 1e3
    S[1, 5] = 1e4
    S[2] = -S[0]
    want = A.softmax(S / math.sqrt(D)) @ V
    for sm, pv in ((A.DraftSoftmax(16), A.pv_dsp), (A.CrossbarSoftmax(16), A.CrossbarPV())):
        for p in [*vars(sm).values(), *vars(pv).values()]:                  # vars of the function pv_dsp: none
            if isinstance(p, A.POINTS):
                p.exact = True
        sm.feed = None
        assert np.allclose(sm(S, 1.0, V, 1.0, pv), want, atol=1e-9), type(sm).__name__
    for sm, pv in ((A.DraftSoftmax(16), A.pv_dsp), (A.CrossbarSoftmax(16), A.CrossbarPV())):  # quantized: finite, close
        O = sm(S, 1.0, V, 1.0, pv)
        assert np.isfinite(O).all() and np.abs(O[1] - V[5]).max() <= 2, type(sm).__name__   # the row of one key: V[5]


def t_zero_operands():
    X, w = A.data(N, DM, D, 6)
    X[:3] = 0                                                              # Q, K, V of 3 rows are 0: their products are 0
    att = A.dpe(w, 128, 64)
    att.calibrate(X)
    t = att.trace(X)
    assert np.isfinite(t["Y"]).all() and not t["S"][:3].any() and not t["S"][:, :3].any()


def t_full_core_is_the_rtl_reference():
    rng = np.random.default_rng(8)
    for head, bkv, I, ofr in (("dsp", 16, 64, fp.OB_DSP - 8), ("hybrid", 16, 64, 0), ("hybrid", 32, 256, 0)):
        qb = fp.QK_BITS[head]
        Q, K = (rng.integers(-(1 << (qb - 1)), 1 << (qb - 1), (N, D)) for _ in range(2))
        V = rng.integers(-128, 128, (N, D))
        sm = A.FullSoftmax(head, bkv, I, ofr, cfg=fp.softmax_cfg(head, N, bkv, N, D, I))
        O = sm((Q @ K.T).astype(float), 1.0, V.astype(float), 1.0, A.pv_dsp) * 2 ** ofr
        want = fp.core(Q.tolist(), K.tolist(), V.tolist(), head, N, D, bkv, 512 if I == 256 else 128, I)["O"]
        assert np.array_equal(O, want), (head, bkv)


def t_full_softmax_masks_the_keys_above_n():
    # 48 keys in a softmax of 64: the 16 keys above n have no weight, also when the scores are 0.001 nat (a leak would
    # scale O by 48/64)
    rng = np.random.default_rng(9)
    n = 48
    for head, bkv, I, ofr, qb, tol in (("dsp", 16, 64, fp.OB_DSP - 8, fp.QB, 2.0), ("hybrid", 16, 64, 0, 8, 0.75)):
        Q, K = (rng.integers(-(1 << (qb - 1)), 1 << (qb - 1), (n, D)).astype(float) for _ in range(2))
        V = rng.integers(-127, 128, (n, D)).astype(float)
        Sc = Q @ K.T
        for nats in (5.0, 1e-3):
            s_step = nats * math.sqrt(D) / np.abs(Sc).max()
            O = A.FullSoftmax(head, bkv, I, ofr)(Sc * s_step, s_step, V, 1.0, A.pv_dsp)
            err = np.abs(O - A.softmax(Sc * s_step / math.sqrt(D)) @ V).max() * 2 ** ofr          # in LSB of O
            assert O.shape == (n, D) and err < tol, (head, nats, err)


def t_recorded_head():
    rng = np.random.default_rng(2)
    folder = HERE.parent / "work" / "tmp" / "test_heads"
    folder.mkdir(parents=True, exist_ok=True)
    X, w = rng.normal(size=(2, 32, 64)), {k: rng.normal(0, 0.1, (64, 16)) for k in ("Wq", "Wk", "Wv")}
    np.savez(folder / "smollm-135m_n32.npz", X=X, Wo=rng.normal(0, 0.1, (16, 64)), **w)
    Xs, ws, model, native = A.recorded(folder / "smollm-135m_n32.npz")
    assert model == "smollm-135m" and Xs.shape == (2, 32, 64) and np.array_equal(ws["q"], w["Wq"]) and ws["o"].shape == (16, 64)
    assert native == 32                                                                       # an old record: n is native
    np.savez(folder / "bert-tiny_n32.npz", X=X, Wo=rng.normal(0, 0.1, (16, 64)), native=16, **w)
    assert A.recorded(folder / "bert-tiny_n32.npz")[2:] == ("bert-tiny", 16)
    records = []
    text = A.report(Xs[1], ws, "the title", records, model=model, dm=64, n=32, d=16, seed=1)
    assert "the title: Y against the float64 attention" in text and len(records) == 9        # floor, 3 heads x 2 sizes, 2 DSP heads
    assert all(r["model"] == model and r["seed"] == 1 and r["n"] == 32 and 0 < r["rel"] < 1 for r in records)
    assert {(r["impl"], r["crossbar"]) for r in records} >= {("dpe", "128x64"), ("dsp-full", ""), ("hybrid-full", "512x256")}


def t_floor():
    X, w = A.data(N, DM, D, 5)
    Yt = A.truth(X, w)["Y"]
    fl = A.error(A.floor(X, w), Yt)["rel_rms"]
    exact_inside = A.truth(A.q8(X), {k: A.q8(v) for k, v in w.items()})["Y"]
    assert np.allclose(A.floor(X, w), A.q8(exact_inside)) and 0 < fl < 0.05                 # 8-bit in and out
    assert fl > A.error(exact_inside, Yt)["rel_rms"]                                        # the 8-bit Y adds to it
    assert fl < A.error(A.dsp_full(w).run(X), Yt)["rel_rms"]             # no design is closer than the floor here
    records = []
    A.base_records(X, w, records, model="m", seed=3)
    assert [(r["impl"], r["crossbar"], r["seed"]) for r in records] == [("floor", "", 3)] and math.isclose(records[0]["rel"], fl)


def t_full_softmax_has_the_temperature_of_the_truth():
    # the core of a full head against a float64 softmax(Q K^T / sqrt(d)) V of its own Q, K and V
    X, w = A.data(128, 128, 64, 7)
    for att, fo, tol in ((A.dsp_full(w), 8, 2.0), (A.hybrid_full(w, 128, 64), 0, 0.75)):
        att.calibrate(X)
        t = att.trace(X)
        Q, K, V = t["Q"], t["K"], t["V"]
        for scale, ok in ((1.0, True), (math.log(2), False)):              # a temperature off by ln 2 must fail
            Of = A.softmax(Q @ K.T / 8 * scale) @ V
            err = np.abs(t["O"] - Of).max() / att.v.step * 2 ** fo         # in LSB of O
            assert (err < tol) == ok, (fo, scale, err)


def t_calibration():
    X, w = A.data(N, DM, D, 5)
    for att in list(heads(w).values()) + [A.dsp_full(w), A.hybrid_full(w, 128, 64)]:
        att.run(X)
        assert att.ready and all(not getattr(p, "calibrate", False) for p in att.points())
        for p in att.points():
            if isinstance(p, A.Shift):
                assert p.peak <= p.hi * p.step and (p.peak > p.hi * p.step / 2 or p.peak == 0)   # the smallest step
            elif isinstance(p, A.Adc):
                assert np.isclose(p.step * 127, p.peak)
            elif isinstance(p, A.Exp):
                assert math.exp(p.peak) <= 255 * p.step * (1 + 1e-12) < 2 * math.exp(p.peak)
        assert np.array_equal(att.run(X), att.run(X))                       # the ranges stay


def t_same_input():
    X, w = A.data(N, DM, D, 5)
    for att in list(heads(w).values()) + [A.dsp_full(w), A.hybrid_full(w, 128, 64)]:
        assert att.x is A.q8
        assert np.array_equal(att.q.W, A.q8(w["q"])) and np.array_equal(att.o.W, A.q8(w["o"]))


def t_truth():
    X, w = A.data(N, DM, D, 5)
    t = A.truth(X, dict(w, q=np.zeros_like(w["q"])))                        # all scores 0: each row of P is 1/n
    assert np.allclose(t["O"], np.tile((X @ w["v"]).mean(0), (N, 1))) and np.allclose(t["Y"], t["O"] @ w["o"])
    t = A.truth(X, dict(w, q=w["q"] * 1e4))                                 # one-hot rows: no overflow in exp
    assert np.isfinite(t["Y"]).all()


def t_error_metrics():
    Y = np.random.default_rng(1).normal(size=(8, 4))
    e = A.error(Y, Y)
    assert e["sqnr"] == math.inf and e["rel_rms"] == 0 and math.isclose(e["cosine"], 1) and e["max_err"] == 0
    e = A.error(2 * Y, Y)
    assert math.isclose(e["sqnr"], 0, abs_tol=1e-12) and math.isclose(e["cosine"], 1)
    e = A.error(-Y, Y)
    assert math.isclose(e["sqnr"], -20 * math.log10(2)) and math.isclose(e["cosine"], -1)
    e = A.error(1.01 * Y, Y)
    assert math.isclose(e["sqnr"], 40)                                     # 1 % error: 40 dB
    e = A.error(0 * Y, Y)                                                   # a head that gives 0: cosine 0, not NaN
    assert math.isclose(e["sqnr"], 0, abs_tol=1e-12) and e["cosine"] == 0


def t_breakdown():
    X, w = A.data(N, DM, D, 5)
    Yt = A.truth(X, w)["Y"]
    for att, exact_scores in ((A.dsp_full(w), True), (A.hybrid_full(w, 128, 64), True), (A.dsp_draft(w), False),
                              (A.dpe(w, 128, 64), False)):
        err, Y = A.breakdown(att, X, w)
        assert list(err) == list("XQKVSOY") and np.array_equal(Y, att.run(X))
        assert err["X"][0] == err["X"][1] > 30                              # 8-bit X, against X itself
        assert math.isclose(err["Y"][0], A.error(Y, Yt)["sqnr"])            # total of Y = the SQNR of the head
        assert (err["S"][1] == math.inf) == exact_scores, err["S"]          # the exact scores of the full heads
    err, _ = A.breakdown(A.dsp_full(w), X, w)
    assert err["O"][1] > 40, err                                           # the full softmax adds almost no error


def t_heads_are_close():
    # with the real tables each head is close to the float64 attention: a wrong unit or temperature gives ~0 dB
    X, w = A.data(N, DM, D, 5)
    Yt = A.truth(X, w)["Y"]
    for name, att in list(heads(w).items()) + [("dsp-full", A.dsp_full(w)), ("hybrid-full", A.hybrid_full(w, 128, 64))]:
        assert A.error(att.run(X), Yt)["sqnr"] > 10, name


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((k, v) for k, v in globals().items() if k.startswith("t_")):
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as e:
            fails += 1
            print(f"FAIL {name}: {e}")
    sys.exit(1 if fails else 0)
