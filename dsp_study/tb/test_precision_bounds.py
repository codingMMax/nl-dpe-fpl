#!/usr/bin/env python3
"""test_precision_bounds.py: the tests of dsp_study/precision_bounds.py (exp.md D39). Run: python3 dsp_study/tb/test_precision_bounds.py"""
from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY))
import precision_bounds as pb  # noqa: E402

F, K = 17, pb.K_EXP
R22, R32 = pb.rho(22), pb.rho(32)                                             # the score scales of the two heads


def holds(w: int, lo: int, hi: int) -> bool:
    """A signed w-bit value holds every integer in [lo, hi]."""
    return -(1 << (w - 1)) <= lo and hi <= (1 << (w - 1)) - 1


def raises(fn, *args, **kw) -> bool:
    try:
        fn(*args, **kw)
    except ValueError:
        return True
    return False


def scores(z, r):
    """The integer scores of the logits z (octaves) at the scale r."""
    return np.rint(np.asarray(z) / (r / 2.0 ** K)).astype(np.int64)


def model_o(S, V, f, r, go):
    l, o = pb.softmax_pv(S, V, f, K, r, go)
    return o * float(1 << go) / l[:, None]


def t_sbits_at_the_edges_and_for_ranges_that_do_not_hold_zero():
    cases = ((0, 0, 1), (-1, 0, 1), (0, 1, 2), (-2, 1, 2), (-128, 127, 8), (-129, 127, 9), (-128, 128, 9),
             (-2 ** 31, 2 ** 31 - 1, 32), (-2 ** 31 - 1, 0, 33), (3, 5, 4), (-5, -3, 4))
    for lo, hi, want in cases:
        assert pb.sbits(lo, hi) == want, (lo, hi, pb.sbits(lo, hi), want)
        assert holds(want, lo, hi) and (want == 1 or not holds(want - 1, lo, hi)), (lo, hi)
    assert raises(pb.sbits, 1, 0)
    assert pb.lim(8) == (-128, 127) and pb.lim(1) == (-1, 0) and raises(pb.lim, 0)


def t_dot_matches_a_search_of_all_operand_pairs_and_is_minimal():
    for wa in range(1, 6):
        for wb in range(1, 6):
            (al, ah), (bl, bh) = pb.lim(wa), pb.lim(wb)
            prods = [a * b for a in range(al, ah + 1) for b in range(bl, bh + 1)]
            for k in (1, 2, 5):
                lo, hi = k * min(prods), k * max(prods)
                w = pb.dot(wa, wb, k)
                assert holds(w, lo, hi) and (w == 1 or not holds(w - 1, lo, hi)), (wa, wb, k, w)
    assert raises(pb.dot, 8, 8, 0) and pb.dot(8, 8, 1) == 16                 # (-128)(-128) = 2^14 needs 16 bits


def t_the_projection_output_of_the_sweep():
    assert [pb.dot(8, 8, d) for d in pb.hs.DMODEL] == [23, 23, 24, 24, 25, 25]
    for d in pb.hs.DMODEL:                                                    # 15 + ceil(log2 d), one more for 2^k
        assert pb.dot(8, 8, d) - (15 + (d - 1).bit_length()) == (1 if d & (d - 1) == 0 else 0), d


def t_pv_and_l_bits_against_a_search_and_the_known_values():
    for f in (1, 2, 3):
        for wv in (1, 2, 3):
            vl, vh = pb.lim(wv)
            for n in (1, 3):
                prods = [p * v for p in range(1 << f) for v in range(vl, vh + 1)]
                lo, hi = n * min(prods), n * max(prods)
                w = pb.pv(f, wv, n)
                assert holds(w, lo, hi) and (w == 1 or not holds(w - 1, lo, hi)), (f, wv, n, w)
                assert pb.l_bits(f, n) == (n * ((1 << f) - 1)).bit_length()
    assert pb.pv(17, 8, 16) == 29 and pb.pv(17, 8, 2048) == 36 and pb.l_bits(17, 2048) == 28 and pb.l_bits(1, 1) == 1
    for bad in ((0, 8, 4), (4, 8, 0)):
        assert raises(pb.pv, *bad)
    assert raises(pb.l_bits, 0, 4) and raises(pb.l_bits, 4, 0)


def t_mode_and_limbs_at_the_port_edges():
    got = [pb.mode(*w) for w in ((1, 1), (8, 8), (9, 9), (10, 9), (18, 19), (19, 18), (19, 19), (18, 20), (27, 27), (28, 8))]
    assert got == ["9x9 (4/DSP)"] * 3 + ["18x19 (2/DSP)"] * 3 + ["27x27 (1/DSP)"] * 3 + [">27 (several DSPs)"], got
    assert pb.mode(pb.DBITS + 1, pb.CBITS + 1) == "18x19 (2/DSP)"            # the unsigned d on the 19-bit port
    assert [pb.limbs(w) for w in (1, 18, 19, 32, 35, 36, 52, 53)] == [1, 1, 2, 2, 2, 3, 3, 4] and raises(pb.limbs, 0)
    for w in range(1, 80):                                                    # the parts hold the operand, and no part less does
        k = pb.limbs(w)
        assert 18 + 17 * (k - 1) >= w and (k == 1 or 18 + 17 * (k - 2) < w), w
    assert pb.mode(pb.OBITS, pb.RBITS + 1) == "27x27 (1/DSP)" and pb.mode(pb.OBITS + 1, 19) == ">27 (several DSPs)"
    assert pb.RBITS == pb.OBITS - 1 == 26                                     # an unsigned value on the signed port


def t_widest_widths_are_maximal_and_a_cap_that_fits_nothing_is_refused():
    for cap in (16, 24, 32, 40, 64):
        w, o, ob = pb.widest_qk(cap), pb.widest_o(cap), pb.o_bits(cap)
        assert pb.dot(w, w, 64) <= cap < pb.dot(w + 1, w + 1, 64), (cap, w)
        assert pb.dot(o, 8, 64) <= cap < pb.dot(o + 1, 8, 64), (cap, o)
        assert ob & (ob - 1) == 0 and ob <= o < 2 * ob, (cap, o, ob)          # the largest power of two in widest_o
    assert (pb.widest_qk(32), pb.widest_o(32)) == (13, 18)
    assert [pb.o_bits(c) for c in (16, 24, 32, 40, 64)] == [2, 8, 16, 16, 32]
    assert raises(pb.widest_qk, 1) and raises(pb.widest_o, 1) and raises(pb.o_bits, 1)
    assert raises(pb.widest_qk, 10 ** 6)                                      # no upper bound: refused, not 127


def t_p_bits_is_the_port_or_the_block_sum_whichever_is_less():
    for cap in (12, 16, 24, 29, 32, 40, 64):
        for wv in (1, 8, 11, 12, 13):
            if raises(pb.p_bits, cap, wv):
                assert pb.pv(1, wv, pb.BKV) > cap, (cap, wv)                  # refused only if one bit of P is too much
                continue
            f = pb.p_bits(cap, wv)
            assert pb.pv(f, wv, pb.BKV) <= cap and (f == 17 or pb.pv(f + 1, wv, pb.BKV) > cap), (cap, wv, f)
    assert [pb.p_bits(32, wv) for wv in (8, 11, 12, 13)] == [17, 17, 16, 15]
    assert (pb.p_bits(24), pb.p_bits(64), pb.p_bits(12)) == (12, 17, 1) and raises(pb.p_bits, 11)


def t_accum_keeps_l_exact_and_rounds_the_block_sums_into_the_cap():
    assert [pb.accum(32, n, 17) for n in pb.hs.SEQ] == [(24, 5, 27), (25, 6, 27), (26, 7, 27), (27, 8, 27), (28, 9, 27)]
    assert pb.accum(32, 2048, 13) == (24, 5, 27) and pb.accum(64, 2048, 17) == (28, 9, 27)   # o is the 27x27 port
    assert pb.accum(32, 16, 17) == (21, 2, 27) and pb.accum(32, 16, 13) == (17, 0, 25)        # a small sum is exact
    for cap in (16, 24, 32, 40):
        ob = min(cap, pb.OBITS)
        for n in (16, 128, 2048, 4096):
            for f in (4, 13, 17):
                l, go, o = pb.accum(cap, n, f)
                assert go >= 0 and o <= ob and o + go == pb.pv(f, 8, n) and l == pb.l_bits(f, n)
                assert go == 0 or o == ob                                     # it rounds only what is over the bits of o
    assert [pb.log2n(n) for n in (1, 2, 3, 16, 17, 2048)] == [0, 1, 2, 4, 5, 11] and raises(pb.log2n, 0)
    assert [pb.scale_bits(w, 2048, 17) for w in (1, 8, 16, 32)] == [3, 10, 14, 14]
    assert [pb.scale_bits(16, n, 17) for n in (16, 128, 256, 2048, 8192)] == [17, 17, 17, 14, 12]   # the port, then n
    assert pb.scale_bits(8, 2048, 4) == 4                                     # l has F bits at the least
    assert raises(pb.scale_bits, 0, 2048, 17) and raises(pb.scale_bits, 8, 2048, 0) and raises(pb.scale_bits, 8, 2 ** 24, 17)


def t_the_exp_unit_at_its_edges_and_over_all_inputs():
    f, k = 13, 12
    assert int(pb.exp_unit(0, f, k)) == (1 << f) - 1                          # 1.0 does not fit F bits: the largest code
    assert int(pb.exp_unit(0, f, k, 1 << f)) == 1 << f                        # alpha has one more code: 1.0
    assert int(pb.exp_unit(f << k, f, k)) == 1                                # 2^-13 is one LSB
    assert int(pb.exp_unit(14 << k, f, k)) == 1 and int(pb.exp_unit((14 << k) + 1, f, k)) == 0   # half an LSB, then 0
    assert int(pb.exp_unit(2 ** 62, f, k)) == 0                               # a very large distance
    p = pb.exp_unit(np.arange(16 << k), f, k)                                 # every u of the 4-bit integer field
    assert p.min() == 0 and p.max() == (1 << f) - 1 and (np.diff(p) <= 0).all(), "P never grows with u"
    assert np.abs(p[1 << k: 4 << k] - p[: 3 << k] / 2).max() <= 0.5          # one step of 1.0 in u halves P, to a rounding
    u = np.arange(19 << K)                                                    # the design: 17 bits, K = 12
    own = np.abs(pb.exp_unit(u, F, K) - np.minimum(2.0 ** (F - u / 2.0 ** K), (1 << F) - 1)).max()
    assert 1.0 < own < 1.6, own                                              # the table, the floor of the step, the shift
    t = pb.exp_table(F)                                                       # the table that the RTL holds
    assert t.size == 257 and int(t[0]) == 1 << F and int(t[256]) == 1 << (F - 1) and int(t[128]) == 92682
    slope = t[:-1] - t[1:]
    assert slope.min() > 0 and slope.max() == 354 and int(slope.max()).bit_length() == 9, (slope.min(), slope.max())
    assert raises(pb.exp_table, 0) and raises(pb.exp_table, 33)
    for bad in ((13, 7), (0, 12), (33, 12), (13, 41)):
        assert raises(pb.exp_unit, 0, *bad), bad
    assert raises(pb.exp_unit, -1, f, k) and raises(pb.exp_unit, np.array([0, -5]), f, k)


def t_conv_consts_and_conv_for_fine_coarse_and_bad_scales():
    rng = np.random.default_rng(1)
    for r in [R22, R32, 0.2199, 0.22, 0.4375, 50.0, 2.0 ** 14] + list(2.0 ** rng.uniform(-30, 12, 40)):
        sh, c, e = pb.conv_consts(r, K, F)
        step = r * 2.0 ** sh
        assert sh >= 0 and (1 << 15) <= c < (1 << 16) and e >= 1, (r, sh, c, e)
        assert abs(c / 2.0 ** e - step) <= step * 2.0 ** -15, (r, c, e)       # the mantissa holds the scale
        assert sh == 0 or ((1 << pb.DBITS) * step >= (F + 1) * 2.0 ** K > (1 << pb.DBITS) * step / 2), r   # the least cut
        top = (((1 << pb.DBITS) - 1) << sh) - ((1 << sh) >> 1) - 1            # the largest d below the saturation
        d = np.unique(np.concatenate([[0, 1, top], rng.integers(0, top + 1, 2000)]))
        u, sat = pb.conv(d, (sh, c, e))
        assert not sat.any() and int(u[0]) == 0 and (np.diff(u) >= 0).all(), r
        assert (np.abs(u - d * r) <= 0.5 * step + 0.5 + d * r * 2.0 ** -15).all(), r   # the cut, the rounding, the mantissa
        u, sat = pb.conv(np.array([top + 1, 2 ** 62]), (sh, c, e))
        assert sat.all() and (u >= (F + 1) * 2.0 ** K - step - 1).all(), r    # the top of the cut reaches P = 0
    assert pb.conv_consts(R22, K, F) == (1, 36933, 17) and pb.conv_consts(R32, K, F) == (11, 36933, 17)
    for bad in (0.0, -1.0, math.nan, math.inf, 2.0 ** 20):                    # the last: a score LSB of 256 octaves
        assert raises(pb.conv_consts, bad, K, F), bad
    assert raises(pb.conv, -1, (1, 36933, 17)) and raises(pb.rho, 1)


def t_softmax_pv_exact_cases_and_refused_shapes():
    n, go = 2048, 9
    V = np.random.default_rng(2).integers(-128, 128, size=(n, 3))
    l, o = pb.softmax_pv(np.zeros((2, n), dtype=np.int64), np.full((n, 3), -128), F, K, R22, go)   # every key at the maximum
    assert (l == n * ((1 << F) - 1)).all() and (o * (1 << go) == -128 * l[:, None]).all()
    assert int(l.max()).bit_length() == 28 and int(np.abs(o).max()).bit_length() + 1 == 27          # the widths of the design
    S = np.zeros((4, n), dtype=np.int64)                                      # one key far over the others, in each block place
    at = [0, 15, 16, n - 1]
    S[np.arange(4), at] = 2 ** 31
    S[3, :100] = -2 ** 31                                                     # and the lowest score of the lane in the same row
    l, o = pb.softmax_pv(S, V, F, K, R32, go)
    want = (((1 << F) - 1) * V[at] + (1 << (go - 1))) >> go                   # the block sum of the one key, rounded
    assert (l == (1 << F) - 1).all() and (o == want).all(), (l, o - want)
    one = np.random.default_rng(3).integers(-30000, 30000, size=(5, 16))      # one block: no carry
    u, sat = pb.conv(one.max(1, keepdims=True) - one, pb.conv_consts(R22, K, F))
    P = np.where(sat, 0, pb.exp_unit(u, F, K))
    l, o = pb.softmax_pv(one, V[:16], F, K, R22, 0)
    assert (l == P.sum(1)).all() and (o == P @ V[:16]).all()
    Sg = scores(np.random.default_rng(4).normal(0, 3 / math.log(2), (6, n)), R22)
    perm = np.concatenate([b * 16 + np.random.default_rng(5 + b).permutation(16) for b in range(n // 16)])
    a, b = pb.softmax_pv(Sg, V, F, K, R22, go), pb.softmax_pv(Sg[:, perm], V[perm], F, K, R22, go)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all(), "the order of the keys in a block changes nothing"
    for bad in ((np.zeros((2, 100)), V[:100]), (np.zeros((2, 8)), V[:8]), (np.zeros((2, 32)), V[:16]), (np.zeros(32), V[:32]),
                (np.zeros((2, 32)), V[:32, 0])):
        assert raises(pb.softmax_pv, bad[0], bad[1], F, K, R22, 0), [x.shape for x in bad]
    assert raises(pb.softmax_pv, np.zeros((2, 32)), V[:32], F, K, R22, -1)


def t_softmax_pv_against_the_float_softmax():
    n = 2048
    rng = np.random.default_rng(6)
    V = rng.integers(-128, 128, size=(n, 4))
    err = {}
    for r in (R22, R32):
        cs = {"gauss 3": rng.normal(0, 3 / math.log(2), (16, n)), "gauss 8": rng.normal(0, 8 / math.log(2), (16, n)),
              "rising": np.linspace(0, 40, n)[None, :] + rng.normal(0, 0.3, (16, n)),
              "falling": -np.linspace(0, 40, n)[None, :] + rng.normal(0, 0.3, (16, n))}
        tail = np.full((16, n), -14.01)                                      # the others just under half an LSB of 13 bits
        tail[np.arange(16), rng.integers(0, n, 16)] = 0.0
        cs["tail"] = tail
        for name, z in cs.items():
            S = scores(z, r)
            ref = pb.float_o(S, V, r, K)
            for f in (13, 17):
                got = model_o(S, V, f, r, pb.accum(32, n, f)[1])
                assert (got >= V.min(0) - 1e-9).all() and (got <= V.max(0) + 1e-9).all(), "O is a mean of V"
                err[name, f] = np.abs(got - ref).max()
        assert err["gauss 3", 17] < 0.1 and err["gauss 8", 17] < 0.1 and err["rising", 17] < 0.05 and err["falling", 17] < 0.05, err
        assert err["tail", 13] > 5 and err["tail", 17] < 0.5, err             # 13 bits lose the tail; 17 bits keep it
        assert err["gauss 3", 13] > 3 * err["gauss 3", 17], err
    ref = pb.float_o(np.array([[0, 0], [5, -5]]), np.array([[10.0], [20.0]]), 2.0 ** K, K)        # 1 octave for each LSB
    assert abs(ref[0, 0] - 15) < 1e-12 and abs(ref[1, 0] - (10 + 20 * 2.0 ** -10) / (1 + 2.0 ** -10)) < 1e-12


def t_final_scale_against_the_exact_quotient():
    rng = np.random.default_rng(7)
    for n, fo, lb in ((2048, 8, 14), (2048, 0, 10), (128, 8, 17), (128, 0, 10), (16, 8, 17), (16, 0, 2), (4096, 8, 13)):
        ln, go = pb.log2n(n), pb.accum(32, n, F)[1]                           # the rounding shift of the design
        top = n * ((1 << F) - 1)                                              # l of the softmax: 2^F - 1 to n (2^F - 1)
        l = np.concatenate([[2 ** F - 1, 2 ** F, 2 ** F + 1, top - 1, top], rng.integers(2 ** F - 1, top + 1, 300)])
        frac = np.concatenate([[-1.0, 1.0, 0.0], rng.uniform(-1, 1, 5)])      # O from -128 to 127: a mean of int8 values
        o = np.trunc(frac[None, :] * 127 * l[:, None] / (1 << go)).astype(np.int64)
        o[:, 0] = -((128 * l) >> go)                                          # the most negative O
        got = pb.final_scale(l, o, go, fo, lb, 8 + fo, F, ln)
        tol = 1 + 2.0 ** (8 + fo + 1 - lb)                                    # the rounding, and the cut of l and of r
        for i in range(l.size):
            for j in range(o.shape[1]):
                num, den = int(o[i, j]) << (go + fo), int(l[i])
                exact = (2 * num + den) // (2 * den)                          # the quotient, rounded half up
                assert abs(int(got[i, j]) - exact) <= tol, (n, fo, lb, int(l[i]), int(o[i, j]), int(got[i, j]), exact)
        assert got.min() >= -(128 << fo) and got.max() <= (128 << fo) - 1, (n, fo, lb, got.min(), got.max())
        assert (got[:, 0] <= -(128 << fo) + tol).all(), (n, fo, lb)
    # O = -128 with the smallest mantissa of l and each lower bit set: the cut of l gives -32772, and O saturates
    over = (np.array([2 ** 27 + 2 ** 14 - 1]), np.array([[-(2 ** 25 + 2 ** 12 - 1)]]), 9, 8, 14)
    assert int(pb.final_scale(*over, 17, F, 11)[0, 0]) == -32772 and int(pb.final_scale(*over, 16, F, 11)[0, 0]) == -32768
    exact = (np.array([2 ** F, 2 ** (F + 4) - 1]), np.array([[7 << (F - 2), -3 << (F - 2)], [(1 << 26) - 1, -(1 << 26)]]))
    got = pb.final_scale(*exact, 2, 0, 10, 8, F, 4)                           # l = 2^F: no cut; then the two ends of o
    assert got.tolist() == [[7, -3], [127, -128]], got
    ok = (np.array([2 ** F]), np.array([[8]]))
    for bad in ((np.array([0]), ok[1], 2, 0, 10, 8, F, 4), (np.array([2 ** (F - 1) - 1]), ok[1], 2, 0, 10, 8, F, 4),
                (np.array([2 ** (F + 4)]), ok[1], 2, 0, 10, 8, F, 4), (ok[0], np.array([8]), 2, 0, 10, 8, F, 4),
                (np.array([2 ** F, 2 ** F]), ok[1], 2, 0, 10, 8, F, 4), (ok[0], np.array([[1 << 26]]), 2, 0, 10, 8, F, 4),
                (ok[0], np.array([[-(1 << 26) - 1]]), 2, 0, 10, 8, F, 4), (*ok, 2, 0, 1, 8, F, 4), (*ok, 2, 0, F + 1, 8, F, 4),
                (*ok, 2, 0, 16, 8, F, 10), (*ok, 2, 40, 10, 8, F, 4), (*ok, 2, 0, 10, 0, F, 4), (*ok, 2, 0, 10, 8, F, -1)):
        assert raises(pb.final_scale, *bad), bad[2:]


def t_p_error_falls_with_k_and_a_big_grid_is_sampled():
    e = {k: pb.p_error(F, k, pb.rho(22, k)) for k in (8, 10, 12, 14)}
    assert e[8] > e[10] > e[12] > e[14] > 1 and e[8] > 100 and e[12] < 20, e
    assert pb.p_error(F, K, R22, points=1000) <= e[12]                       # a sampled grid is a lower bound
    assert 5 < pb.p_error(F, K, R32) < 20                                     # 5 x 10^8 distances: sampled
    assert pb.p_error(13, K, pb.rho(22)) < 3                                  # 13 bits: about 2 LSB


def t_the_design_of_the_two_heads():
    g = pb.design(32, 2048)
    assert (g["F"], g["K"], g["ui"], g["u"], g["wq"], g["wv"], g["wo"]) == (17, 12, 5, 17, 13, 8, 16), g
    assert (g["s_hyb"], g["s_dsp"], g["l"], g["block"], g["go"], g["o"], g["out_dsp"]) == (22, 32, 28, 29, 9, 27, 30), g
    assert (g["lb_hyb"], g["lb_dsp"], g["proj"]) == (10, 14, (23, 25)), g
    short = pb.design(32, 128)                                               # P does not change with n; the rounding does
    assert (short["F"], short["u"], short["l"], short["go"], short["o"]) == (17, 17, 24, 5, 27), short
    assert (short["lb_hyb"], short["lb_dsp"]) == (10, 17), short             # fewer keys: more bits for the reciprocal
    low = pb.design(24, 2048)
    assert (low["F"], low["ui"], low["wq"], low["wo"], low["s_dsp"], low["l"], low["go"], low["o"]) == (12, 4, 9, 8, 24, 23, 7, 24), low
    wide = pb.design(40, 2048)                                               # the ports limit P and o, not the cap
    assert (wide["F"], wide["wq"], wide["s_dsp"], wide["go"], wide["o"]) == (17, 17, 40, 9, 27), wide
    assert pb.design(32, 2048, wv=12)["F"] == 16
    for bad in ((1, 2048), (8, 2048), (32, 0), (32, 100), (32, 8), (32, 65536)):   # the last: l needs 33 bits
        assert raises(pb.design, *bad), bad
    rows = pb.chain(32, 2048)
    assert [r[0] for r in rows][:3] == ["X, W", "Q, K, V = X W", "S = Q K^T"] and len(rows) == 13
    by = {r[0].strip(): r for r in rows}
    assert "22 bits [9x9 (4/DSP)]" in by["S = Q K^T"][1] and "32 bits [18x19 (2/DSP)]" in by["S = Q K^T"][2]
    assert by["P = 2^-u"][1] == by["P = 2^-u"][2] == "17 bits unsigned" and by["l = sum of P"][1] == "28 bits unsigned, exact"
    assert by["P V, a block of 16"][1] == "29 bits [18x19 (2/DSP)]"
    assert by["o = sum of the blocks"][2] == "27 bits; each block sum rounded by 9 bits"
    assert by["carry (the maximum rises)"][1] == "o x alpha (18 bits unsigned) [27x27 (1/DSP)]"
    assert "(11 bits, 22 with the shift) [27x27 (1/DSP)]" in by["O = o / l"][1]
    assert "(15 bits, 26 with the shift) [27x27 (1/DSP)]" in by["O = o / l"][2]
    assert by["O = o / l"][1].startswith("8 bits (the DPE input)") and by["O = o / l"][2].startswith("16 bits")
    assert by["out = O Wo"][2] == "30 bits [18x19 (2/DSP)]"


def t_the_check_gives_each_value_and_the_widths_of_the_design():
    lines = pb.check(32, 2048)
    rows = {tuple(ln.split()[:3]): [float(x) for x in ln.split()[3:]] for ln in lines if ln.split()[0].isdigit()}
    assert set(rows) == {("13", "12", "5"), ("15", "12", "7"), ("17", "12", "9"), ("17", "14", "9")}, set(rows)
    assert all(len(v) == 6 and all(math.isfinite(x) and x >= 0 for x in v) for v in rows.values()), rows
    best, coarse, fine = rows["17", "12", "9"], rows["13", "12", "5"], rows["17", "14", "9"]
    assert max(best[:3]) < 0.1 and best[3] < 0.5 and best[4] < 1.5 and best[5] < 0.05, best
    assert coarse[1] > 5 * best[1] and coarse[3] > 5, coarse                 # 13 bits: the gaussian case and its tail case
    assert abs(fine[1] - best[1]) < 0.01, (fine, best)                       # a finer u does not change O
    text = "\n".join(lines)
    assert "uniform scores, V = -128, P 17 bits: l 28 bits, o 27 bits signed" in text, text
    assert text.count("final scale,") == 2 and "scores of the DSP-only head (32 bits)" in text
    for ln in lines:
        if ln.strip().startswith("final scale,"):                           # Hybrid: lb 10 of 8 bits; DSP-only: lb 14 of 16
            lsb_o, lsb_v = float(ln.split("worst error ")[1].split()[0]), float(ln.split("(")[1].split()[0])
            assert lsb_o < (1.0 if "Hybrid" in ln else 9.0) and lsb_v < 0.6, ln
    assert "is not run above 62 bits" in "\n".join(pb.check(64, 2048))       # scores of 64 bits: outside the int64 model


def t_the_report_and_the_command_line():
    text = pb.report(32, 2048)
    for want in ("widest w with an exact sum in the cap: 13", "widest w in the cap: 18; O is a power of two of bits: 16",
                 "V  8 bits: P 17 bits, block sum 29 bits", "V 13 bits: P 15 bits, block sum 32 bits",
                 "l bits              24     25     26     27     28", "rounding (bits)      5      6      7      8      9",
                 "DSP-only O 16 bits: lb 14, o (27 bits) x 26 bits unsigned: 27x27 (1/DSP)",
                 "5. THE CHAIN at n = 2048 (P 17 bits, K = 12)", "Y bits      23    23    24    24    25    25",
                 "6. CHECK: the integer model", "<- K"):
        assert want in text, want
    for bad in (["--cap", "1"], ["--n", "0"], ["--n", "100"]):
        try:
            pb.main(bad)
        except SystemExit as e:
            assert "precision_bounds.py:" in str(e), str(e)
        else:
            raise AssertionError(f"{bad} must stop")
    with tempfile.TemporaryDirectory() as d:                                 # from another folder; other caps and n run
        for args, want in (([], "P 17 bits, K = 12"), (["--cap", "40"], "27 bits; each block sum rounded by 9 bits"),
                           (["--n", "128"], "5. THE CHAIN at n = 128"), (["--cap", "16"], "P 4 bits, K = 12"),
                           (["--cap", "64"], "is not run above 62 bits")):
            run = subprocess.run([sys.executable, str(STUDY / "precision_bounds.py"), *args], cwd=d, capture_output=True,
                                 text=True, timeout=120)
            assert run.returncode == 0 and want in run.stdout, (args, run.returncode, run.stderr[-300:])
        run = subprocess.run([sys.executable, str(STUDY / "precision_bounds.py"), "--n", "100"], cwd=d,
                             capture_output=True, text=True, timeout=120)
        assert run.returncode != 0 and "whole blocks of 16 keys" in run.stderr, (run.returncode, run.stderr[-300:])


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
