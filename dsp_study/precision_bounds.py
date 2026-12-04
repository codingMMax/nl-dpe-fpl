#!/usr/bin/env python3
"""precision_bounds.py: the bit widths of the integer attention head, stage by stage, for the DSP-only and the Hybrid
head, and an integer model of its softmax (exp.md D39).
  X int8 -> projection -> QK^T -> softmax (max, exp, sum) -> PV -> final scale -> output projection
A width is the smallest two's-complement width that holds every value of the stage (signed, except P, alpha and l,
which are unsigned). The mode is the arch DSP mode of a multiply (arch/*.xml): four 9x9 products (int_sop_4, 64-bit
result), two 18x19 products (int_sop_2, 37-bit result) or one 27x27 product per DSP (mult_add_int_27x27). The lane
cap (default 32 bits) limits every sum that leaves the DSPs and every stored value.
The softmax: the exp input u is the distance below the exact running maximum in log2 units with K = 12 fraction bits.
P = 2^-u has F bits: the widest unsigned value on the 18-bit port. l = sum of P is exact. Each sum of P V over a block
of 16 keys is rounded before the accumulator o, so that o fits the 27-bit port of the 27x27 mode: the carry and the
final scale are then one multiply for each o. O = o / l by a reciprocal of l that also holds the shift of its row.
Part 6 runs the integer model against a float64 softmax of the same scores. Its score scale (LOGIT_RANGE) is an
assumption; no width depends on it. The script gives bounds, a model and a proposal: it builds nothing.
  python3 dsp_study/precision_bounds.py [--cap 32] [--n 2048]       (from any folder)"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parent            # dsp_study/
sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY / "scripts"))
import head_sweep as hs  # noqa: E402

DH, BKV = hs.D, 16                                 # d_head, and the keys in one softmax block (the RTL's BKV)
CH = 4                                             # DSPs in one chain of the RTL kernels
PORT = (18, 19)                                    # the signed operand ports of the 18x19 mode (int_sop_2)
PRODUCTS = {"9x9 (4/DSP)": (4, 64), "18x19 (2/DSP)": (2, 37), "27x27 (1/DSP)": (1, 64)}   # products per DSP, result bits
OBITS = 27                                         # the accumulator o: one signed port of the 27x27 mode
RBITS = OBITS - 1                                  # the unsigned bits of the other port: alpha, the reciprocal of l
K_EXP = 12                                         # fraction bits of the exp input u
DBITS, CBITS = 18, 16                              # u = d c: d cut to 18 unsigned bits, c a 16-bit mantissa
LOGIT_RANGE = 50.0                                 # part 6 only: the full range of a score is +-50 nat
ROWS, COLS, SEED = 64, 8, 0                        # part 6: query rows, columns of V, the seed
MODEL_BITS = 62                                    # the widest score of the int64 model


# ---- widths ----------------------------------------------------------------------------------------------------------
def sbits(lo: int, hi: int) -> int:
    """The smallest signed width that holds every integer in [lo, hi]."""
    if lo > hi:
        raise ValueError(f"empty range [{lo}, {hi}]")
    w = 1
    if hi > 0:
        w = max(w, hi.bit_length() + 1)
    if lo < 0:
        w = max(w, (-lo - 1).bit_length() + 1)
    return w


def lim(w: int) -> tuple:
    """The range of a signed w-bit value."""
    if w < 1:
        raise ValueError(f"width {w}")
    return -(1 << (w - 1)), (1 << (w - 1)) - 1


def dot(wa: int, wb: int, k: int) -> int:
    """The signed width of the exact sum of k products of a signed wa-bit and a signed wb-bit value."""
    if k < 1:
        raise ValueError(f"{k} products")
    (al, ah), (bl, bh) = lim(wa), lim(wb)
    p = (al * bl, al * bh, ah * bl, ah * bh)
    return sbits(k * min(p), k * max(p))


def pv(F: int, wv: int, n: int) -> int:
    """The signed width of the exact sum of n products P x V: P unsigned 0 .. 2^F - 1, V signed wv bits."""
    if F < 1 or n < 1:
        raise ValueError(f"F {F}, n {n}")
    top, (vl, vh) = (1 << F) - 1, lim(wv)
    return sbits(n * top * vl, n * top * vh)


def l_bits(F: int, n: int) -> int:
    """The unsigned width of l, the sum of n values P in 0 .. 2^F - 1."""
    if F < 1 or n < 1:
        raise ValueError(f"F {F}, n {n}")
    return (n * ((1 << F) - 1)).bit_length()


def mode(wa: int, wb: int) -> str:
    """The arch DSP mode for a signed wa x wb product."""
    if max(wa, wb) <= 9:
        return "9x9 (4/DSP)"
    if (wa <= PORT[0] and wb <= PORT[1]) or (wb <= PORT[0] and wa <= PORT[1]):
        return "18x19 (2/DSP)"
    if max(wa, wb) <= 27:
        return "27x27 (1/DSP)"
    return ">27 (several DSPs)"


def limbs(w: int) -> int:
    """The products of the 18x19 mode for a signed w-bit operand on the 18-bit port: parts of 17 unsigned bits and a
    signed top part of at most 18 bits. The other operand is on the 19-bit port."""
    if w < 1:
        raise ValueError(f"width {w}")
    return 1 if w <= PORT[0] else 1 + -(-(w - PORT[0]) // (PORT[0] - 1))


def widest(ok) -> int:
    """The largest width w in 1 .. 127 with ok(w); ok holds for small w and fails for large w."""
    good = [w for w in range(1, 128) if ok(w)]
    if not good:
        raise ValueError("no width fits")
    if good[-1] == 127:
        raise ValueError("no upper bound below 128 bits")
    return good[-1]


def widest_qk(cap: int, dh: int = DH) -> int:
    """The widest Q and K (both w bits) whose exact QK^T sum fits the cap."""
    return widest(lambda w: dot(w, w, dh) <= cap)


def widest_o(cap: int, dh: int = DH) -> int:
    """The widest O (w bits) whose exact sum with the int8 output weights over d_head terms fits the cap."""
    return widest(lambda w: dot(w, 8, dh) <= cap)


def o_bits(cap: int, dh: int = DH) -> int:
    """The bits of O in the DSP-only head: the largest power of two that widest_o permits. The RTL splits an O word
    into a power of two of words for the output projection (o_rows), so the width of O is a power of two."""
    return 1 << (widest_o(cap, dh).bit_length() - 1)


def p_bits(cap: int, wv: int = 8) -> int:
    """The bits F of P: at most the unsigned bits of the 18-bit port, and the exact sum of P V over one block of BKV
    keys (the sum that leaves the DSPs) fits the cap."""
    fit = [F for F in range(1, PORT[0]) if pv(F, wv, BKV) <= cap]
    if not fit:
        raise ValueError(f"no P width fits: one block sum with V of {wv} bits is wider than the cap")
    return fit[-1]


def accum(cap: int, n: int, F: int, wv: int = 8) -> tuple:
    """(the bits of l, the rounding shift of a block sum, the bits of o) at n keys: l is exact, and each block sum
    of P V loses the bits that the sum of all n keys has above the bits of o (OBITS, or the cap if it is less)."""
    go = max(0, pv(F, wv, n) - min(cap, OBITS))
    return l_bits(F, n), go, pv(F, wv, n) - go


def log2n(n: int) -> int:
    """The bits that n keys add to a sum: ceil(log2 n)."""
    if n < 1:
        raise ValueError(f"n = {n}")
    return (n - 1).bit_length()


def scale_bits(wo: int, n: int, F: int) -> int:
    """The bits lb of l in the final scale O = o / l for an O of wo bits at n keys: 2 guard bits, the reciprocal
    (lb + 1 bits) with the shift of its row (up to log2 n bits) fits the unsigned bits of the 27x27 port, and l has
    at least F bits to cut."""
    if wo < 1 or F < 1:
        raise ValueError(f"O of {wo} bits, P of {F} bits")
    lb = min(wo + 2, RBITS - 1 - log2n(n), F)
    if lb < 2:
        raise ValueError(f"n = {n}: the reciprocal of l does not fit the {RBITS} unsigned bits of the 27x27 port")
    return lb


# ---- the integer model of the softmax and PV ---------------------------------------------------------------------------
def exp_table(F: int) -> np.ndarray:
    """The table of the exp unit: 257 entries t[i] = round(2^F 2^(-i/256)); t[0] = 2^F and t[256] = 2^(F - 1)."""
    if not 1 <= F <= 32:
        raise ValueError(f"F {F}: 1 to 32")
    return np.rint((1 << F) * 2.0 ** (-np.arange(257) / 256)).astype(np.int64)


def exp_unit(u, F: int, K: int, top: int | None = None) -> np.ndarray:
    """The integer exp unit: u = z.f (an integer, K fraction bits, log2 units) -> 2^-u in F fraction bits, from a
    table of 2^(-i/256) (257 entries, 1.0 = 2^F), one linear step on the low K - 8 bits of f, and a rounding shift by
    z. The largest code is `top`: 2^F - 1 for P (the default), 2^F for alpha."""
    if K < 8 or F < 1 or F > 32 or K > 40:
        raise ValueError(f"F {F}, K {K}: K must be 8 to 40 (the table has 256 steps) and F 1 to 32 (int64 model)")
    u = np.asarray(u, dtype=np.int64)
    if (u < 0).any():
        raise ValueError("a negative distance u")
    z, f = np.minimum(u >> K, 62), u & ((1 << K) - 1)
    i, r = f >> (K - 8), f & ((1 << (K - 8)) - 1)
    t = exp_table(F)
    val = t[i] - (((t[i] - t[i + 1]) * r) >> (K - 8))
    return np.minimum((val + ((np.int64(1) << z) >> 1)) >> z, (1 << F) - 1 if top is None else top)


def rho(s_bits: int, K: int = K_EXP) -> float:
    """The u LSBs in one LSB of a score of s_bits bits, with the scale of part 6: full range = +-LOGIT_RANGE nat."""
    if s_bits < 2:
        raise ValueError(f"a score of {s_bits} bits")
    return LOGIT_RANGE / math.log(2.0) / 2.0 ** (s_bits - 1) * 2.0 ** K


def conv_consts(r: float, K: int, F: int) -> tuple:
    """The constants (sh, c, E) of u = d c for the scale r (u LSBs in one score LSB): d is cut to DBITS bits by a
    rounding right shift sh and a saturation, c is a CBITS-bit mantissa, and u = (d c) >> E, rounded. The cut d
    reaches u = F + 1; P is 0 above it."""
    if not (r > 0 and math.isfinite(r)):
        raise ValueError(f"score scale {r}")
    sh = max(0, math.ceil(math.log2((F + 1) * 2.0 ** K / (2.0 ** DBITS * r))))
    step = r * 2.0 ** sh                             # u LSBs in one LSB of the cut d
    E = CBITS - 1 - math.floor(math.log2(step))
    c = int(round(step * 2.0 ** E))
    if c >> CBITS:
        c, E = c >> 1, E - 1
    if E < 1:
        raise ValueError(f"score scale {r}: one score LSB is {r / 2.0 ** K:.3g} octaves, too large for a {CBITS}-bit c")
    return sh, c, E


def conv(d, consts: tuple) -> tuple:
    """(u, saturated) for the distances d >= 0: u in u LSBs, and the mask of the distances at the top of the cut
    (P is 0 there)."""
    sh, c, E = consts
    d = np.asarray(d, dtype=np.int64)
    if (d < 0).any():
        raise ValueError("a negative distance d")
    dc = np.minimum((d + ((1 << sh) >> 1)) >> sh, (1 << DBITS) - 1)
    return (dc * c + (1 << (E - 1))) >> E, dc == (1 << DBITS) - 1


def softmax_pv(S, V, F: int, K: int, r: float, go: int) -> tuple:
    """The online softmax and PV over blocks of BKV keys: the exact running maximum of each row, P = exp_unit of the
    distance to it, the carry of l and o by a multiply with alpha when the maximum rises, l exact, and each block sum
    of P V rounded by go bits. S: (rows, n) integer scores. V: (n, columns) integers. Returns (l, o); O = o 2^go / l."""
    S, V = np.asarray(S, dtype=np.int64), np.asarray(V, dtype=np.int64)
    if S.ndim != 2 or V.ndim != 2 or S.shape[1] != V.shape[0] or S.shape[1] < BKV or S.shape[1] % BKV or go < 0:
        raise ValueError(f"scores {S.shape}, V {V.shape}, go {go}: n keys in whole blocks of {BKV}, V of n rows")
    cs = conv_consts(r, K, F)
    half = (1 << go) >> 1
    l = np.zeros(S.shape[0], dtype=np.int64)
    o = np.zeros((S.shape[0], V.shape[1]), dtype=np.int64)
    m = S[:, :BKV].max(1)
    for b in range(S.shape[1] // BKV):
        s = S[:, b * BKV:(b + 1) * BKV]
        if b:
            mn = np.maximum(m, s.max(1))
            w, sat = conv(mn - m, cs)
            m = mn
            a = np.where(sat, 0, exp_unit(w, F, K, 1 << F))
            l = (l * a + (1 << (F - 1))) >> F
            o = (o * a[:, None] + (1 << (F - 1))) >> F
        u, sat = conv(m[:, None] - s, cs)
        P = np.where(sat, 0, exp_unit(u, F, K))
        l = l + P.sum(1)
        o = o + ((P @ V[b * BKV:(b + 1) * BKV] + half) >> go)
    return l, o


def float_o(S, V, r: float, K: int) -> np.ndarray:
    """The reference: O of a float64 softmax of the same integer scores."""
    S = np.asarray(S, dtype=np.int64)
    w = np.exp((S - S.max(1, keepdims=True)) * (r / 2.0 ** K) * math.log(2.0))
    return (w @ np.asarray(V, dtype=np.float64)) / w.sum(1, keepdims=True)


def final_scale(l, o, go: int, fo: int, lb: int, wo: int, F: int, ln: int) -> np.ndarray:
    """O = o 2^go / l as integer codes of wo bits with fo fraction bits. l has F to F + ln bits (the softmax gives
    2^F - 1 <= l < 2^(F + ln)). L = the top lb bits of l, r = floor(2^(2 lb - 1) / L) is the reciprocal (lb + 1 bits),
    and R = r shifted left by F + ln less the bits of l: the shift of the row is in R, so each o takes one multiply
    and one constant rounding shift. O saturates at its range: the cut of l makes r too large by up to 2^-(lb - 1)."""
    l, o = np.asarray(l, dtype=np.int64), np.asarray(o, dtype=np.int64)
    sf = lb - 1 - fo - go + F + ln
    if l.ndim != 1 or o.ndim != 2 or o.shape[0] != l.size or not 2 <= lb <= F or ln < 0 or lb + 1 + ln > RBITS or sf < 1:
        raise ValueError(f"l {l.shape}, o {o.shape}, lb {lb}, F {F}, ln {ln}, shift {sf}: one l for each row of o, "
                         f"2 <= lb <= F, lb + 1 + ln <= {RBITS} and a shift >= 1")
    bl = np.frexp(l.astype(np.float64))[1].astype(np.int64)         # the bit length of l
    if l.size and ((l < 1).any() or bl.min() < F or bl.max() > F + ln):
        raise ValueError(f"l outside 2^{F - 1} .. 2^{F + ln} - 1")
    lo, hi = lim(OBITS)
    if o.size and (o.min() < lo or o.max() > hi):
        raise ValueError(f"o outside {OBITS} bits")
    lo, hi = lim(wo)
    r = (np.int64(1) << (2 * lb - 1)) // (l >> (bl - lb))
    R = r << (F + ln - bl)
    return np.clip((o * R[:, None] + (np.int64(1) << (sf - 1))) >> sf, lo, hi)


def p_error(F: int, K: int, r: float, points: int = 1 << 20) -> float:
    """The worst |P - 2^F 2^-(d r / 2^K)| in LSB of P over the integer distances d from 0 to the point where P is 0:
    the cut of d, the mantissa c, the table and the rounding. Above `points` distances it takes every stride-th one
    with an odd stride, and the result is then a lower bound."""
    cs = conv_consts(r, K, F)
    top = int((F + 2) * 2.0 ** K / r)
    d = np.arange(0, top + 1, max(1, top // points) | 1, dtype=np.int64)
    u, sat = conv(d, cs)
    return float(np.abs(np.where(sat, 0, exp_unit(u, F, K)) - (1 << F) * 2.0 ** (-d * r / 2.0 ** K)).max())


def cases(n: int, F: int, rng) -> list:
    """The score rows of part 6: (name, the logits in octaves (ROWS, n), V (n, COLS))."""
    V = rng.integers(-128, 128, size=(n, COLS))
    out = [(f"gauss {sd} nat", rng.normal(0, sd / math.log(2.0), (ROWS, n)), V) for sd in (1, 3, 8)]
    for f in (F - 4, F):                             # one key at the maximum; each other key under half an LSB of f bits
        z = np.full((ROWS, n), -(f + 1.01))
        z[np.arange(ROWS), rng.integers(0, n, ROWS)] = 0.0
        out.append((f"tail 2^-{f + 1}", z, V))
    out.append(("rising max", np.linspace(0, 2, n)[None, :] + rng.normal(0, 0.05, (ROWS, n)), V))
    return out


def check(cap: int, n: int) -> list:
    """Part 6: the error of the integer model against the float64 softmax, as text lines."""
    g = design(cap, n)
    F, K = g["F"], g["K"]
    cs = cases(n, F, np.random.default_rng(SEED))

    def run(s_bits, f, z, V, k=K):
        r, go = rho(s_bits, k), accum(cap, n, f, g["wv"])[1]
        S = np.rint(z / (r / 2.0 ** k)).astype(np.int64)
        l, o = softmax_pv(S, V, f, k, r, go)
        return l, o, go, o * float(1 << go) / l[:, None], float_o(S, V, r, k)

    def row(s_bits, f, k=K):
        errs = [np.abs(got - ref).max() for _, _, _, got, ref in (run(s_bits, f, z, V, k) for _, z, V in cs)]
        return f"     {f:>6} {k:>3} {accum(cap, n, f, g['wv'])[1]:>6}  " + " ".join(f"{e:>12.3f}" for e in errs)

    out = [f"   the error of O = o / l in LSB of V, the largest of {ROWS} rows and {COLS} columns of V; the score scale: "
           f"full range = +-{LOGIT_RANGE:g} nat",
           "     P bits   K  round  " + " ".join(f"{name:>12}" for name, _, _ in cs),
           f"   scores of the Hybrid head ({g['s_hyb']} bits)"]
    out += [row(g["s_hyb"], f) for f in (F - 4, F - 2, F) if f >= 1] + [row(g["s_hyb"], F, K + 2)]
    heads = [("Hybrid", g["s_hyb"], 8, g["lb_hyb"]), ("DSP-only", g["s_dsp"], g["wo"], g["lb_dsp"])]
    ln = log2n(n)
    if g["s_dsp"] > MODEL_BITS:                      # the distance of two such scores is outside int64
        out.append(f"   scores of the DSP-only head ({g['s_dsp']} bits): the int64 model is not run above {MODEL_BITS} bits")
        heads = heads[:1]
    else:
        out += [f"   scores of the DSP-only head ({g['s_dsp']} bits)", row(g["s_dsp"], F)]
    l, o, *_ = run(g["s_hyb"], F, np.zeros((ROWS, n)), np.full((n, COLS), -128))
    out.append(f"   uniform scores, V = -128, P {F} bits: l {int(l.max()).bit_length()} bits, "
               f"o {int(np.abs(o).max()).bit_length() + 1} bits signed")
    for head, s_bits, wo, lb in heads:
        l, o, go, got, _ = run(s_bits, F, cs[1][1], cs[1][2])
        fo = wo - g["wv"]
        e = np.abs(final_scale(l, o, go, fo, lb, wo, F, ln) - got * 2.0 ** fo).max()
        out.append(f"   final scale, {head}, O {wo} bits, l cut to {lb} bits: worst error {e:.2f} LSB of O "
                   f"({e / 2.0 ** fo:.3f} LSB of V) against o / l ({cs[1][0]})")
    return out


# ---- the design ------------------------------------------------------------------------------------------------------
def design(cap: int, n: int, wv: int = 8) -> dict:
    """The widths of both heads at n keys under the cap. V has wv bits in both heads."""
    if n < BKV or n % BKV:
        raise ValueError(f"n = {n}: the softmax takes whole blocks of {BKV} keys")
    F = p_bits(cap, wv)
    wq, wo = widest_qk(cap), o_bits(cap)
    l, go, o = accum(cap, n, F, wv)
    if l > cap:
        raise ValueError(f"l needs {l} bits at n = {n}")
    if F + 1 > RBITS:
        raise ValueError(f"alpha of {F + 1} bits does not fit the {RBITS} unsigned bits of the 27x27 port")
    for name, (wa, wb) in (("QK^T", (wq, wq)), ("PV", (F + 1, wv)), ("the output projection", (wo, 8))):
        per, res = PRODUCTS.get(mode(wa, wb), (1, 64))
        if dot(wa, wb, CH * per) > res:
            raise ValueError(f"{name}: one chain of {CH} DSPs is wider than the {res}-bit result of {mode(wa, wb)}")
    ui = (F + 1).bit_length()                        # P is 0 above u = F + 1
    return dict(F=F, K=K_EXP, ui=ui, u=ui + K_EXP, wq=wq, wv=wv, wo=wo, s_hyb=dot(8, 8, DH), s_dsp=dot(wq, wq, DH),
                l=l, block=pv(F, wv, BKV), go=go, o=o, out_dsp=dot(wo, 8, DH), lb_hyb=scale_bits(8, n, F),
                lb_dsp=scale_bits(wo, n, F),
                proj=(min(dot(8, 8, d) for d in hs.DMODEL), max(dot(8, 8, d) for d in hs.DMODEL)))


def chain(cap: int, n: int) -> list:
    """The rows (stage, Hybrid, DSP-only) of the head, input to output."""
    g = design(cap, n)
    F, K = g["F"], g["K"]
    u = f"{g['u']} bits unsigned: {g['ui']} integer + {K} fraction (log2 units)"
    conv_ = f"d cut to {DBITS} bits x a {CBITS}-bit c [{mode(DBITS + 1, CBITS + 1)}]"
    blk = f"{g['block']} bits [{mode(F + 1, g['wv'])}]"
    acc = f"{g['o']} bits; each block sum rounded by {g['go']} bits"
    ln = log2n(n)
    car = f"o x alpha ({F + 1} bits unsigned) [{mode(g['o'], F + 2)}]"
    fin = lambda lb: f"o x the reciprocal of l ({lb + 1} bits, {lb + 1 + ln} with the shift) [{mode(g['o'], lb + 2 + ln)}]"  # noqa: E731
    return [("X, W", "int8", "int8"),
            ("Q, K, V = X W", "8 bits (the DPE keeps the low byte)",
             f"exact {g['proj'][0]} to {g['proj'][1]} bits [{mode(8, 8)}]; Q, K {g['wq']} bits, V {g['wv']} bits"),
            ("S = Q K^T", f"{g['s_hyb']} bits [{mode(8, 8)}]", f"{g['s_dsp']} bits [{mode(g['wq'], g['wq'])}]"),
            ("d = max(S) - S", f"{g['s_hyb'] + 1} bits", f"{g['s_dsp'] + 1} bits"),
            ("u = d c (exp input)", u, u),
            ("  c = scale of S x log2 e x 2^K", conv_, conv_),
            ("P = 2^-u", f"{F} bits unsigned", f"{F} bits unsigned"),
            ("l = sum of P", f"{g['l']} bits unsigned, exact", f"{g['l']} bits unsigned, exact"),
            (f"P V, a block of {BKV}", blk, blk),
            ("o = sum of the blocks", acc, acc),
            ("carry (the maximum rises)", car, car),
            ("O = o / l", f"8 bits (the DPE input); {fin(g['lb_hyb'])}", f"{g['wo']} bits; {fin(g['lb_dsp'])}"),
            ("out = O Wo", "8 bits (the DPE keeps the low byte)", f"{g['out_dsp']} bits [{mode(g['wo'], 8)}]")]


def report(cap: int, n: int) -> str:
    """The bounds, the chain and the check as text."""
    g = design(cap, n)
    F, K, wv = g["F"], g["K"], g["wv"]
    out = []
    w = out.append
    w(f"lane cap {cap} bits, d_head {DH}, blocks of {BKV} keys, n = {n}")
    w(f"\n1. PROJECTION  Y = X W, X and W int8, the exact sum of d_model products: {mode(8, 8)}")
    w("   d_model  " + " ".join(f"{d:>5}" for d in hs.DMODEL))
    w("   Y bits   " + " ".join(f"{dot(8, 8, d):>5}" for d in hs.DMODEL))
    w(f"\n2. QK^T  d_head {DH}")
    w(f"   Hybrid, Q and K int8: {dot(8, 8, DH)} bits, {mode(8, 8)}")
    w("   DSP-only, Q and K cut to w bits:")
    for wq in (8, 10, 12, 13, 14, 16, 18):
        s = dot(wq, wq, DH)
        w(f"     w {wq:>2}: sum {s:>2} bits, {'fits' if s <= cap else 'over'} the cap, {mode(wq, wq)}")
    w(f"   widest w with an exact sum in the cap: {widest_qk(cap)}")
    w("\n3. SOFTMAX")
    w(f"   3a. P = 2^-u, unsigned: the {PORT[0]}-bit port of the 18x19 mode takes {PORT[0] - 1} unsigned bits, and the "
      f"exact sum of P V over a block of {BKV} keys fits the cap")
    for v in (8, 11, 12, 13):
        try:
            w(f"       V {v:>2} bits: P {p_bits(cap, v):>2} bits, block sum {pv(p_bits(cap, v), v, BKV)} bits")
        except ValueError:
            w(f"       V {v:>2} bits: no P width fits")
    w(f"   3b. the accumulators at P {F} bits, V {wv} bits: l is exact; each block sum is rounded before o, which "
      f"has the {OBITS} bits of the 27x27 port")
    w("       n               " + " ".join(f"{k:>6}" for k in hs.SEQ))
    for name, i in (("l bits         ", 0), ("rounding (bits)", 1), ("o bits         ", 2)):
        w(f"       {name} " + " ".join(f"{accum(cap, k, F, wv)[i]:>6}" for k in hs.SEQ))
    w(f"   3c. the exp input u = d c: {g['ui']} integer bits (P is 0 above u = {F + 1}) and K fraction bits; d cut to "
      f"{DBITS} bits, c a {CBITS}-bit mantissa: {mode(DBITS + 1, CBITS + 1)}")
    w("       the worst error of P over the distances d, in LSB of P")
    w("       K     u bits   Hybrid scores   DSP-only scores")
    for k in (8, 10, 12, 14):
        w(f"       {k:>2}   {g['ui'] + k:>6}   {p_error(F, k, rho(g['s_hyb'], k)):>13.2f}   "
          f"{p_error(F, k, rho(g['s_dsp'], k)):>15.2f}{'   <- K' if k == K else ''}")
    w(f"   3d. carry: the exact running maximum; alpha = 2^-(the rise of the maximum), {F + 1} bits unsigned (1.0 = 2^{F}); "
      f"o ({g['o']} bits) x alpha: {mode(g['o'], F + 2)}")
    w(f"   3e. final scale O = o / l: l cut to lb bits, a reciprocal of lb + 1 bits that takes the shift of its row "
      f"(up to {log2n(n)} bits), one multiply, a constant shift, a saturation of O")
    for head, wo, lb in (("Hybrid", 8, g["lb_hyb"]), ("DSP-only", g["wo"], g["lb_dsp"])):
        w(f"       {head:<8} O {wo:>2} bits: lb {lb}, o ({g['o']} bits) x {lb + 1 + log2n(n)} bits unsigned: "
          f"{mode(g['o'], lb + 2 + log2n(n))}")
    w("\n4. OUTPUT PROJECTION  O (w bits) x Wo (int8), the exact sum over d_head terms")
    w("   " + ", ".join(f"w {x}: {dot(x, 8, DH)} bits" for x in (8, 13, 16, 18, 19)) + f"; widest w in the cap: "
      f"{widest_o(cap)}; O is a power of two of bits: {g['wo']}")
    w(f"\n5. THE CHAIN at n = {n} (P {F} bits, K = {K})")
    rows = chain(cap, n)
    a = max(len(r[0]) for r in rows)
    b = max(len(r[1]) for r in rows)
    w(f"   {'stage':<{a}}  {'Hybrid':<{b}}  DSP-only")
    w("\n".join(f"   {s:<{a}}  {h:<{b}}  {d}" for s, h, d in rows))
    w(f"\n6. CHECK: the integer model of the softmax and PV against a float64 softmax, n = {n}")
    return "\n".join(out + check(cap, n))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cap", type=int, default=32, help="the lane cap in bits (default 32)")
    ap.add_argument("--n", type=int, default=max(hs.SEQ), help="the keys of the chain and of the check (default 2048)")
    a = ap.parse_args(argv)
    try:
        print(report(a.cap, a.n))
    except ValueError as e:
        raise SystemExit(f"precision_bounds.py: {e} (cap {a.cap}, n {a.n})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
