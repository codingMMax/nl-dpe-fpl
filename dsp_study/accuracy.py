#!/usr/bin/env python3
"""accuracy.py: the accuracy of the attention head implementations against a float64 attention (exp.md D43).
Five implementations. Each is a wrapper that gives an Attention object with the layers of its dataflow:
  dpe            the DPE-based head (rtl/)          crossbar projections, log-domain DIMMs, the log-carry softmax
  dsp_draft      the DSP-only head of dsp/          dsp_full      the DSP-only head of dsp/full_precision/
  hybrid_draft   the Hybrid head of hybrid/         hybrid_full   the Hybrid head of hybrid/full_precision/
The five heads take the same 8-bit X and weights. A layer computes real values; a quantization point keeps a value in
the bits of the hardware: the ADC of a crossbar, the EXP and the LOG table (the ACAM, or the CLB tables of the DSP
kernels: one table for each function), a shift. Attention.run(X): the first run sets the range of each point
(calibration), the second gives Y. breakdown(att, X, w) gives the SQNR of each layer: total and alone.
  python3 dsp_study/accuracy.py [--n 128 2048] [--dm 128] [--d 64] [--seed 11 ...] [--json FILE]
  python3 dsp_study/accuracy.py --heads model_utils/heads/bert-tiny_n128.npz ... [--json FILE] [--base]     (real models, D45;
  --base: only the floor, D46)"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

STUDY = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
for _p in (STUDY, STUDY / "dsp" / "full_precision"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import precision_bounds as pb  # noqa: E402
import ref as fp  # noqa: E402  (dsp/full_precision/ref.py: the full-precision softmax)

LN2 = math.log(2)
LOG_STEP = math.log(127) / 255            # the LOG table: ln of a magnitude code of 1 to 127, as an 8-bit code
SIZES = ("128x64", "512x256")


# ---- the quantization points ---------------------------------------------------------------------------------------------
def q8(A):
    """A as 8-bit signed codes with the step max|A| / 127 (the inputs X and the weights): the real values."""
    s = np.abs(A).max() / 127 or 1.0
    return np.clip(np.floor(A / s + 0.5), -127, 127) * s


class Adc:
    """The ADC of a crossbar (the ACAM in the identity form): a signed 8-bit code, step = the largest |x| / 127."""

    def __init__(self):
        self.peak, self.calibrate, self.exact = 0.0, True, False

    def __call__(self, x):
        if self.calibrate:
            self.peak = max(self.peak, float(np.abs(x).max()))
        self.step = self.peak / 127 or 1.0
        return x if self.exact else np.clip(np.floor(x / self.step + 0.5), -127, 127) * self.step


class Shift:
    """A digital value cut to `bits` bits: the step is the smallest power of two with no saturation of the largest
    input, the value is rounded to the nearest (a shift with half a step added first: in a DSP the accumulator starts
    at that half) and saturates."""

    def __init__(self, bits, signed=True):
        self.hi = (1 << (bits - 1 if signed else bits)) - 1
        self.lo = -self.hi if signed else 0
        self.peak, self.calibrate, self.exact = 0.0, True, False

    def __call__(self, x):
        if self.calibrate:
            self.peak = max(self.peak, float(np.abs(x).max()))
        self.step = 2.0 ** math.ceil(math.log2(self.peak / self.hi)) if self.peak > 0 else 1.0
        return x if self.exact else np.clip(np.floor(x / self.step + 0.5), self.lo, self.hi) * self.step


class RowShift:
    """A shift for each row (a leading-one detector): the step of a row is the smallest power of two with no saturation
    of the largest magnitude of the row; rounded to the nearest. Gives the values and the step of each row (a column
    for a matrix)."""

    def __init__(self, bits, signed=True):
        self.hi = (1 << (bits - 1 if signed else bits)) - 1
        self.exact = False

    def __call__(self, x):
        peak = np.abs(x).max(axis=-1, keepdims=True) if x.ndim > 1 else np.abs(x)
        step = 2.0 ** np.ceil(np.log2(np.where(peak > 0, peak, self.hi) / self.hi))
        return (x if self.exact else np.clip(np.floor(x / step + 0.5), -self.hi, self.hi) * step), step


class Exp:
    """One use of the EXP table: e^x as an 8-bit code with the step 2^k / 255. k is the smallest integer with e^x <= 2^k
    for each input of the calibration (an offset of k ln 2 at the input, a shift at the output)."""

    def __init__(self):
        self.peak, self.calibrate, self.exact = -np.inf, True, False

    def __call__(self, x):
        if self.exact:
            return np.exp(x)
        if self.calibrate:
            self.peak = max(self.peak, float(np.max(x)))
        k = math.ceil(self.peak / LN2) if np.isfinite(self.peak) else 0
        self.step = 2.0 ** k / 255
        return np.clip(np.floor(np.exp(x - k * LN2) * 255 + 0.5), 0, 255) * self.step


class Log:
    """The LOG table: ln m of the magnitude code m = |x| / step (1 to 127) of a digital value, as an 8-bit code. The
    caller adds ln(step). A zero gives -inf: its products are 0."""

    def __init__(self):
        self.exact = False

    def __call__(self, x, step):
        with np.errstate(divide="ignore"):
            m = np.abs(x) / step
            return np.log(m) if self.exact else np.floor(np.log(np.rint(m)) / LOG_STEP + 0.5) * LOG_STEP


POINTS = (Adc, Shift, RowShift, Exp, Log)


# ---- the GEMMs (projections) ---------------------------------------------------------------------------------------------
@dataclass
class DspGemm:
    """proj.v on DSPs: X W exact, then a shift to `bits` bits."""
    W: np.ndarray
    out: Shift

    def __call__(self, x):
        return self.out(x @ self.W)

    @property
    def step(self):
        return self.out.step


@dataclass
class CrossbarGemm:
    """The crossbar GEMM: the partial sum of each crossbar of R rows through one ADC, the exact sum of the crossbars,
    and a shift to 8 bits if there is more than one crossbar."""
    W: np.ndarray
    R: int
    adc: Adc = field(default_factory=Adc)

    def __post_init__(self):
        self.out = Shift(8) if self.W.shape[0] > self.R else None

    def __call__(self, x):
        y = self.adc(np.stack([x[:, i:i + self.R] @ self.W[i:i + self.R] for i in range(0, self.W.shape[0], self.R)])).sum(0)
        return y if self.out is None else self.out(y)

    @property
    def step(self):
        return self.adc.step if self.out is None else self.out.step


# ---- the DIMMs -----------------------------------------------------------------------------------------------------------
@dataclass
class DspScores:
    """dimm.v, QK^T: the exact sums; the draft heads cut them to 8 bits (out)."""
    out: Shift | None = None

    def __call__(self, Q, K, sq, sk):
        S, self.step = Q @ K.T, sq * sk
        if self.out is not None:
            S = self.out(S)
            self.step = self.out.step
        return S


@dataclass
class CrossbarScores:
    """The DIMM of the DPE-based head, QK^T in the log domain: LOG of Q and K, the EXP of each sum (one product), its
    sign, the exact sum over d; the score to 8 bits by a shift."""
    log: Log = field(default_factory=Log)
    exp: Exp = field(default_factory=Exp)
    out: Shift = field(default_factory=lambda: Shift(8))

    def __call__(self, Q, K, sq, sk):
        LQ, LK = self.log(Q, sq) + math.log(sq), self.log(K, sk) + math.log(sk)
        S = sum(np.outer(np.sign(Q[:, t]), np.sign(K[:, t])) * self.exp(LQ[:, t, None] + LK[None, :, t]) for t in range(Q.shape[1]))
        S = self.out(S)
        self.step = self.out.step
        return S


def pv_dsp(P, V):
    """dimm.v, PV: the exact sums."""
    return P @ V


@dataclass
class CrossbarPV:
    """The DIMM of the DPE-based head, PV in the log domain: P comes as its log (s - m) / sqrt(d), LOG of V, the EXP of
    each sum, its sign, the exact sum over the keys of the block."""
    log: Log = field(default_factory=Log)
    exp: Exp = field(default_factory=Exp)

    def __call__(self, logp, V, v_step):
        LV = self.log(V, v_step) + math.log(v_step)
        return sum(np.sign(V[c]) * self.exp(logp[:, c, None] + LV[None, c]) for c in range(V.shape[0]))


# ---- the softmax: each block of keys calls the PV DIMM -----------------------------------------------------------------
def blocks(n, bkv):
    return [slice(b, b + bkv) for b in range(0, n, bkv)]


@dataclass
class DraftSoftmax:
    """dsp/softmax.v (= hybrid/softmax.v): the online softmax. p and the carry factor a by the EXP table; l = a l + sum p
    and o = a o + PV exact; l and o to 7 and 8 bits with a shift for each row after each block; O = EXP(-LOG l) o, then
    8 bits. feed: the saturation of a score difference at the 8-bit table input (None: no saturation)."""
    bkv: int
    feed: int | None = 128
    exp: Exp = field(default_factory=Exp)
    inv: Exp = field(default_factory=Exp)
    log: Log = field(default_factory=Log)
    lq: RowShift = field(default_factory=lambda: RowShift(7, signed=False))
    oq: RowShift = field(default_factory=lambda: RowShift(8))
    out: Shift = field(default_factory=lambda: Shift(8))

    def __call__(self, S, s_step, V, v_step, pv):
        r, m = 1 / math.sqrt(V.shape[1]), None
        diff = lambda a: (a if self.feed is None else np.maximum(a, -self.feed * s_step)) * r  # noqa: E731
        for k in blocks(S.shape[0], self.bkv):
            mx = S[:, k].max(1) if m is None else np.maximum(m, S[:, k].max(1))
            p = self.exp(diff(S[:, k] - mx[:, None]))
            if m is None:
                l, o = p.sum(1), pv(p, V[k])
            else:
                a = self.exp(diff(m - mx))
                l, o = a * l + p.sum(1), a[:, None] * o + pv(p, V[k])
            m, (l, sl), (o, so) = mx, self.lq(l), self.oq(o)
        return self.out((self.inv(-self.log(l, sl)) / sl)[:, None] * o)


@dataclass
class CrossbarSoftmax:
    """The log-carry softmax of the DPE-based head: p = EXP of (s - m) / sqrt(d) for l, the PV DIMM on the log of p;
    l and o to 7 and 8 bits with a shift for each row after each block; the carry a l and a o by EXP of
    (m_old - m) / sqrt(d) + LOG of the mantissa; O = +-EXP(LOG|o| - LOG l) with the row shifts, then 8 bits."""
    bkv: int
    feed: int | None = 128
    exp_p: Exp = field(default_factory=Exp)
    exp_l: Exp = field(default_factory=Exp)
    exp_o: Exp = field(default_factory=Exp)
    exp_e: Exp = field(default_factory=Exp)
    log: Log = field(default_factory=Log)
    lq: RowShift = field(default_factory=lambda: RowShift(7, signed=False))
    oq: RowShift = field(default_factory=lambda: RowShift(8))
    out: Shift = field(default_factory=lambda: Shift(8))

    def __call__(self, S, s_step, V, v_step, pv):
        r, m = 1 / math.sqrt(V.shape[1]), None
        diff = lambda a: (a if self.feed is None else np.maximum(a, -self.feed * s_step)) * r  # noqa: E731
        for k in blocks(S.shape[0], self.bkv):
            mx = S[:, k].max(1) if m is None else np.maximum(m, S[:, k].max(1))
            logp = diff(S[:, k] - mx[:, None])
            ps, op = self.exp_p(logp).sum(1), pv(logp, V[k], v_step)
            if m is None:
                l, o = ps, op
            else:
                la = diff(m - mx)
                l = self.exp_l(la + self.log(l, sl)) * sl + ps
                o = np.sign(o) * self.exp_o(la[:, None] + self.log(o, so)) * so + op
            m, (l, sl), (o, so) = mx, self.lq(l), self.oq(o)
        return self.out(np.sign(o) * self.exp_e(self.log(o, so) - self.log(l, sl)[:, None]) * (so / sl[:, None]))


@dataclass
class FullSoftmax:
    """full_precision/softmax.v: the integer softmax of precision_bounds.py (ref.softmax), all rows at once, with the
    temperature 1/sqrt(d) from the step of the scores (or the given cfg). O has o_frac bits below the step of V. The
    softmax has a power of two of keys: the keys above n are masked (64 log2 units below the lowest score, V = 0: their
    weight is exactly 0)."""
    head: str
    bkv: int
    I: int
    o_frac: int
    cfg: dict | None = None

    def __call__(self, S, s_step, V, v_step, pv):
        n, d = S.shape[0], V.shape[1]
        N = 1 << (n - 1).bit_length()
        cfg = self.cfg or full_cfg(self.head, n, N, self.bkv, d, self.I, s_step)
        Sc, Vc = np.rint(S / s_step).astype(np.int64), np.rint(V / v_step).astype(np.int64)
        if N > n:
            low = Sc.min() - math.ceil(64 * LN2 * math.sqrt(d) / s_step)
            Sc = np.concatenate([Sc, np.full((n, N - n), low)], axis=1)
            Vc = np.concatenate([Vc, np.zeros((N - n, d), dtype=np.int64)])
            cfg = dict(cfg, SB=63)                                # the range check of ref.softmax: the masked score is lower
        s = Sc.reshape(n, N // self.bkv, self.bkv).transpose(1, 0, 2)
        P = fp.softmax(s, np.zeros((N // self.bkv, n, d), dtype=np.int64), cfg)["P"]   # P does not use o_part
        op = np.stack([pv(P[b], Vc[k]) for b, k in enumerate(blocks(N, self.bkv))])
        return fp.softmax(s, op, cfg)["O"] * v_step / 2 ** self.o_frac


def full_cfg(head, rows, N, bkv, d, I, s_qk):
    """The parameters of the full softmax of N keys with a temperature of 1/sqrt(d): one score LSB is s_qk / sqrt(d)
    nat."""
    cfg = fp.softmax_cfg(head, rows, bkv, N, d, I)
    r = s_qk / math.sqrt(d) / math.log(2) * 2 ** fp.KE          # u LSBs in one score LSB (precision_bounds.rho)
    cfg.update(zip(("CSH", "CC", "CE"), pb.conv_consts(r, fp.KE, fp.PB)))
    return cfg


# ---- the head ------------------------------------------------------------------------------------------------------------
@dataclass
class Attention:
    """One head as its layers. q, k, v, o: the GEMMs. qk: the QK^T DIMM. softmax: the online softmax; it calls the PV
    DIMM pv for each block of keys. x: the 8-bit input."""
    q: Callable
    k: Callable
    v: Callable
    o: Callable
    qk: Callable
    softmax: Callable
    pv: Callable
    x: Callable = q8
    ready: bool = False

    def points(self):
        return [p for layer in (self.q, self.k, self.v, self.o, self.qk, self.softmax, self.pv)
                for p in vars(layer).values() if isinstance(p, POINTS)]

    def trace(self, X):
        """The real values of each layer: X, Q, K, V, S (Q K^T / sqrt(d)), O and Y."""
        t = dict(X=self.x(X))
        t.update(Q=self.q(t["X"]), K=self.k(t["X"]), V=self.v(t["X"]))
        S = self.qk(t["Q"], t["K"], self.q.step, self.k.step)
        t["S"] = S / math.sqrt(t["Q"].shape[1])
        t["O"] = self.softmax(S, self.qk.step, t["V"], self.v.step, self.pv)
        t["Y"] = self.o(t["O"])
        return t

    def calibrate(self, X):
        """The first run on X sets the range of each quantization point; then the ranges stay."""
        if not self.ready:
            self.trace(X)
            for p in self.points():
                p.calibrate = False
            self.ready = True

    def run(self, X):
        self.calibrate(X)
        return self.trace(X)["Y"]


def softmax(S):
    P = np.exp(S - S.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


def truth(X, w):
    """The float64 attention, each layer: Q = X W_q, K = X W_k, V = X W_v, S = Q K^T / sqrt(d), O = softmax(S) V,
    Y = O W_o."""
    t = dict(X=X, Q=X @ w["q"], K=X @ w["k"], V=X @ w["v"])
    t["S"] = t["Q"] @ t["K"].T / math.sqrt(w["q"].shape[1])
    t["O"] = softmax(t["S"]) @ t["V"]
    t["Y"] = t["O"] @ w["o"]
    return t


def floor(X, w):
    """The floor (exp.md D46): Y of the float64 head that reads the 8-bit X and weights and writes an 8-bit Y, nothing
    else rounded: each design reads and writes 8 bits, so none is better."""
    return q8(truth(q8(X), {k: q8(v) for k, v in w.items()})["Y"])


def base_records(X, w, records, **tags):
    """The record of the floor for one input (impl "floor", no crossbar)."""
    e = error(floor(X, w), truth(X, w)["Y"])
    records.append(dict(tags, impl="floor", crossbar="", sqnr=e["sqnr"], rel=e["rel_rms"], cosine=e["cosine"]))


def breakdown(att, X, w):
    """The SQNR of each layer, as (total, alone). total: the layer's output against the ground truth at that layer.
    alone: against the float64 form of the same layer on the real value of its own input, so the error that the layer
    adds. Also Y."""
    att.calibrate(X)
    r, t = att.trace(X), truth(X, w)
    alone = dict(X=X, Q=r["X"] @ w["q"], K=r["X"] @ w["k"], V=r["X"] @ w["v"], S=r["Q"] @ r["K"].T / math.sqrt(w["q"].shape[1]),
                 O=softmax(r["S"]) @ r["V"], Y=r["O"] @ w["o"])
    return {k: (error(r[k], t[k])["sqnr"], error(r[k], alone[k])["sqnr"]) for k in t}, r["Y"]


def bkv_dsp(R, C):
    """B_kv of the DSP kernels (D19, scripts/mapping.bkv_dsp): 16, or Q = min(R, C) / 8 if 16 is not a multiple of Q."""
    q = min(R, C) // 8
    return 16 if 16 % q == 0 else q


# ---- the five implementations --------------------------------------------------------------------------------------------
def dsp_gemm(W, bits):
    return DspGemm(q8(W), Shift(bits))


def crossbar_gemm(W, R):
    return CrossbarGemm(q8(W), R)


def dpe(w, R, C):
    """The DPE-based head (rtl/): the crossbar projections, the log-domain DIMMs, the log-carry softmax (16 keys)."""
    return Attention(*(crossbar_gemm(w[k], R) for k in "qkvo"), qk=CrossbarScores(), softmax=CrossbarSoftmax(16), pv=CrossbarPV())


def dsp_draft(w):
    """The DSP-only head of dsp/: Q, K, V, the scores, O and Y of 8 bits; the draft softmax (16 keys)."""
    return Attention(*(dsp_gemm(w[k], 8) for k in "qkvo"), qk=DspScores(Shift(8)), softmax=DraftSoftmax(16), pv=pv_dsp)


def dsp_full(w):
    """The DSP-only head of dsp/full_precision/: Q, K of 13 bits, V of 8 bits, the exact scores, the full softmax with
    an O of 16 bits (8 bits below the step of V), Y of 8 bits."""
    return Attention(dsp_gemm(w["q"], fp.QB), dsp_gemm(w["k"], fp.QB), dsp_gemm(w["v"], fp.VB), dsp_gemm(w["o"], 8),
                     qk=DspScores(), softmax=FullSoftmax("dsp", 16, 64, fp.OB_DSP - 8), pv=pv_dsp)


def hybrid_draft(w, R, C):
    """The Hybrid head of hybrid/: the crossbar projections, the DSP kernels of dsp/ (8-bit scores, the draft softmax)."""
    return Attention(*(crossbar_gemm(w[k], R) for k in "qkvo"), qk=DspScores(Shift(8)), softmax=DraftSoftmax(bkv_dsp(R, C)),
                     pv=pv_dsp)


def hybrid_full(w, R, C):
    """The Hybrid head of hybrid/full_precision/: the crossbar projections, the exact scores, the full softmax, O of
    8 bits."""
    return Attention(*(crossbar_gemm(w[k], R) for k in "qkvo"), qk=DspScores(),
                     softmax=FullSoftmax("hybrid", bkv_dsp(R, C), min(R, C), 0), pv=pv_dsp)


IMPLEMENTATIONS = (("dpe", dpe, SIZES), ("dsp-draft", dsp_draft, ("",)), ("dsp-full", dsp_full, ("",)),
                   ("hybrid-draft", hybrid_draft, SIZES), ("hybrid-full", hybrid_full, SIZES))


# ---- the check ---------------------------------------------------------------------------------------------------------------
def error(Y, Yt):
    """The SQNR in dB, the relative RMS error, the cosine similarity, and the largest absolute error in units of the std
    of Yt."""
    e, n, nt = Y - Yt, np.linalg.norm(Y), np.linalg.norm(Yt)
    rel = np.linalg.norm(e) / nt
    return dict(sqnr=-20 * math.log10(rel) if rel > 0 else math.inf, rel_rms=rel, cosine=(Y * Yt).sum() / (n * nt or 1.0),
                max_err=np.abs(e).max() / Yt.std())


def data(n, dm, d, seed):
    """X ~ N(0, 1) (n x dm); W_q, W_k, W_v ~ N(0, 1/dm) (dm x d); W_o ~ N(0, 1/d) (d x dm)."""
    rng = np.random.default_rng(seed)
    w = {k: rng.normal(0, dm ** -0.5, (dm, d)) for k in "qkv"}
    w["o"] = rng.normal(0, d ** -0.5, (d, dm))
    return rng.normal(0, 1, (n, dm)), w


def recorded(path):
    """A recorded head of a real model (scripts/real_heads.py, exp.md D45): X of each run, the weights, the model name,
    and the native length of the model (above it, X joins several inputs)."""
    z = np.load(path, allow_pickle=False)
    native = int(z["native"]) if "native" in z.files else z["X"].shape[1]
    return z["X"], dict(q=z["Wq"], k=z["Wk"], v=z["Wv"], o=z["Wo"]), Path(path).stem.rsplit("_n", 1)[0], native


def report(X, w, title, records=None, **tags):
    """The tables of one head on one input: Y of each implementation and crossbar size, the SQNR of each layer, and the
    target. records: a list that gets one record of Y for each implementation and crossbar size, with the tags
    (accuracy_page.py reads them)."""
    Yt = truth(X, w)["Y"]
    rows = {}
    if records is not None:
        base_records(X, w, records, **tags)
    for name, make, sizes in IMPLEMENTATIONS:
        for size in sizes:
            rows[name, size] = breakdown(make(w, *map(int, size.split("x"))) if size else make(w), X, w)
            if records is not None:
                e = error(rows[name, size][1], Yt)
                records.append(dict(tags, impl=name, crossbar=size, sqnr=e["sqnr"], rel=e["rel_rms"], cosine=e["cosine"]))
    out = [f"\n{title}: Y against the float64 attention",
           f"{'implementation':<14} {'crossbar':<9} {'SQNR dB':>8} {'cosine':>8} {'max err / std':>14}"]
    for (name, size), (_, Y) in rows.items():
        e = error(Y, Yt)
        out.append(f"{name:<14} {size or '-':<9} {e['sqnr']:>8.1f} {e['cosine']:>8.4f} {e['max_err']:>14.3f}")
    for i, title in ((0, "total: the output of each layer against the ground truth at that layer"),
                     (1, "alone: each layer against its float64 form on its own input (the error that the layer adds)")):
        out += [f"\nSQNR in dB, {title}", f"{'implementation':<14} {'crossbar':<9} " + " ".join(f"{k:>6}" for k in "XQKVSOY")]
        out += [f"{name:<14} {size or '-':<9} " + " ".join(f"{err[k][i]:>6.1f}" for k in "XQKVSOY") for (name, size), (err, _) in rows.items()]
    sq = {key: error(Y, Yt)["sqnr"] for key, (_, Y) in rows.items()}
    out.append("\nsame accuracy: the target is the SQNR of Y of dpe at each crossbar size")
    for size in SIZES:
        cand = [("dsp-draft", ""), ("dsp-full", ""), ("hybrid-draft", size), ("hybrid-full", size)]
        out.append(f"{size:<9} target {sq['dpe', size]:5.1f} dB: " + ", ".join(
            f"{h} {sq[h, s]:.1f} ({'meets' if sq[h, s] >= sq['dpe', size] else 'below'})" for h, s in cand))
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, nargs="+", default=[128, 2048])
    ap.add_argument("--dm", type=int, nargs="+", default=[128])
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--seed", type=int, nargs="+", default=[11])
    ap.add_argument("--heads", type=Path, nargs="+", help="recorded heads of real models (model_utils/heads/*.npz) "
                    "in place of the random data: each run of each file")
    ap.add_argument("--json", type=Path, help="also write one record of Y for each head, crossbar size and shape")
    ap.add_argument("--base", action="store_true", help="with --heads: only the records of the floor (D46)")
    a = ap.parse_args(argv)
    records = []
    for path in a.heads or []:
        Xs, w, model, native = recorded(path)
        (n, dm), d = Xs.shape[1:], w["q"].shape[1]
        for run, X in enumerate(Xs):
            tags = dict(model=model, dm=dm, n=n, d=d, native=native, seed=run)
            if a.base:
                base_records(X, w, records, **tags)
                continue
            print(report(X, w, f"{model}, n {n}, d_model {dm}, d {d}, run {run}", records, **tags), flush=True)
    for seed in [] if a.heads else a.seed:
        for dm in a.dm:
            for n in a.n:
                X, w = data(n, dm, a.d, seed)
                print(report(X, w, f"n {n}, d_model {dm}, d {a.d}, seed {seed}", records, model="random", dm=dm, n=n,
                             d=a.d, seed=seed), flush=True)
    if a.json:
        a.json.write_text(json.dumps(records, indent=0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
