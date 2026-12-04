#!/usr/bin/env python3
"""ref.py: the expected values of each module of dsp/full_precision/ in plain integer arithmetic (PLAN.md section 5).
The widths come from precision_bounds.py (exp.md D39), which is also the model of the softmax.
  python3 dsp_study/dsp/full_precision/run.py ref <module>      prints the smallest case of a module
The functions take and give lists of Python integers: a value is exact at any width."""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent             # dsp_study/dsp/full_precision/
STUDY = HERE.parents[1]                            # dsp_study/
sys.dont_write_bytecode = True
for _p in (STUDY, STUDY / "tb"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import precision_bounds as pb  # noqa: E402
from head_ref import geometry  # noqa: E402  (tb/head_ref.py: the derived sizes of the core at a shape)

QB = pb.widest_qk(32)                              # bits of Q and K in the DSP-only head: 13
VB = 8                                             # bits of V
OB_DSP = pb.o_bits(32)                             # bits of O in the DSP-only head: 16
PB = pb.p_bits(32, VB)                             # bits of P: 17, unsigned


def clog2(n: int) -> int:
    if n < 1:
        raise ValueError(f"clog2({n})")
    return (n - 1).bit_length()


def sat(v: int, bits: int) -> int:
    """v, saturated to a signed value of `bits` bits."""
    if bits < 1:
        raise ValueError(f"{bits} bits")
    return max(-(1 << (bits - 1)), min((1 << (bits - 1)) - 1, v))


# ---- the projection (proj.v) -------------------------------------------------------------------------------------------
def proj_form(form: str, dm: int) -> dict:
    """The widths and the shift of one use of dsp_proj at an inner dimension dm. qk: Q or K, the value of today with
    QB - 8 more bits below it. v: V, as today. out: the output projection, with O of 16 bits (8 more bits below)."""
    s = clog2(dm)
    forms = {"qk": dict(AB=8, CB=QB, SHIFT=max(0, s - (QB - 8))), "v": dict(AB=8, CB=VB, SHIFT=s),
             "out": dict(AB=OB_DSP, CB=8, SHIFT=s + (OB_DSP - 8))}
    if form not in forms:
        raise ValueError(f"projection form {form!r}: one of {sorted(forms)}")
    return forms[form]


def proj(X: list, W: list, shift: int, cb: int) -> list:
    """Y = sat(X W >> shift) to cb bits: row m, column j. X: rows of dm values. W: dm rows of d int8 values."""
    if not X or not W or any(len(r) != len(W) for r in X) or any(len(r) != len(W[0]) for r in W) or shift < 0:
        raise ValueError(f"X {len(X)} x {len(X[0]) if X else 0}, W {len(W)} x {len(W[0]) if W else 0}, shift {shift}")
    return [[sat(sum(x[k] * W[k][j] for k in range(len(W))) >> shift, cb) for j in range(len(W[0]))] for x in X]


def rnd(rows: int, cols: int, rng: random.Random, bits: int = 8, part: int = 0) -> list:
    """rows x cols random signed values of `bits` bits; part > 0 gives values of bits - part bits (no saturation)."""
    lo, hi = -(1 << (bits - part - 1)), (1 << (bits - part - 1)) - 1
    return [[rng.randint(lo, hi) for _ in range(cols)] for _ in range(rows)]


# ---- the DIMM (dimm.v) ---------------------------------------------------------------------------------------------------
def dimm_form(form: str, bkv: int = pb.BKV, dh: int = pb.DH) -> dict:
    """The widths of one use of dsp_dimm. qk_hyb: QK^T of the Hybrid head. qk_dsp: QK^T of the DSP-only head. pv: PV
    of both heads, a block of bkv keys. OW is the exact sum of the instance."""
    forms = {"qk_hyb": dict(AB=8, BB=8, A_UNS=0, OW=pb.dot(8, 8, dh)), "qk_dsp": dict(AB=QB, BB=QB, A_UNS=0, OW=pb.dot(QB, QB, dh)),
             "pv": dict(AB=PB, BB=VB, A_UNS=1, OW=pb.pv(PB, VB, bkv))}
    if form not in forms:
        raise ValueError(f"DIMM form {form!r}: one of {sorted(forms)}")
    return forms[form]


def dimm(A: list, B: list, ow: int) -> list:
    """C = A B, the exact sums as signed values of ow bits (a sum that needs more bits wraps, as in the RTL). A: rows
    of K values, already signed or unsigned as the instance takes them. B: K rows of N values."""
    if not A or not B or any(len(r) != len(B) for r in A) or any(len(r) != len(B[0]) for r in B) or ow < 1:
        raise ValueError(f"A {len(A)} x {len(A[0]) if A else 0}, B {len(B)} x {len(B[0]) if B else 0}, {ow} bits")
    out = []
    for a in A:
        row = []
        for j in range(len(B[0])):
            v = sum(a[k] * B[k][j] for k in range(len(B))) & ((1 << ow) - 1)
            row.append(v - (1 << ow) if v >> (ow - 1) else v)
        out.append(row)
    return out


def urnd(rows: int, cols: int, rng: random.Random, bits: int) -> list:
    """rows x cols random unsigned values of `bits` bits."""
    return [[rng.randint(0, (1 << bits) - 1) for _ in range(cols)] for _ in range(rows)]


# ---- the exp unit and its table (softmax.v, nl.v) -----------------------------------------------------------------------
KE = pb.K_EXP                                      # fraction bits of the exp input u: 12


def nl_table_text() -> str:
    """The module nl_table of softmax.v and nl.v: the table of the exp unit as a case ROM. Entry i is
    {t[i] - t[i+1], t[i]}, 9 and 18 bits, with t = precision_bounds.exp_table. scripts/check_modules.py compares the
    module in the two files with this text."""
    t = pb.exp_table(PB)
    rows = [f"8'h{i:02x}: exp27 = 27'h{(int(t[i] - t[i + 1]) << 18) | int(t[i]):07x};" for i in range(256)]
    body = "\n".join("            " + "  ".join(rows[i:i + 4]) for i in range(0, 256, 4))
    return f"""module nl_table #(
    parameter MODE = 2                      // 2 EXP: the table of 2^(-i/256). It is the only mode
) (
    input  wire [7:0]  x,                   // i: the top 8 fraction bits of the exp input u
    output wire [26:0] y                    // {{t[i] - t[i+1] (9 bits), t[i] (18 bits)}}, t[i] = round(2^17 2^(-i/256))
);
    function [26:0] exp27;
        input [7:0] v;
        case (v)
{body}
            default: exp27 = 27'h0000000;
        endcase
    endfunction

    generate
        if (MODE == 2) begin : g_exp
            assign y = exp27(x);
        end else begin : g_bad_param
            nl_table_mode_outside_domain u_bad ();
        end
    endgenerate
endmodule"""


# ---- the softmax (softmax.v) ---------------------------------------------------------------------------------------------
HEADS = {"hybrid": dict(QB=8, OB=8), "dsp": dict(QB=QB, OB=OB_DSP)}    # bits of Q and K at the core, and of O


def score_bits(head: str, D: int = pb.DH) -> int:
    """The bits of one score of a head: the exact sum of Q K^T over D values. 22 and 32 bits at d = 64."""
    if head not in HEADS:
        raise ValueError(f"head {head!r}: one of {sorted(HEADS)}")
    return pb.dot(HEADS[head]["QB"], HEADS[head]["QB"], D)


def softmax_cfg(head: str, S: int, BKV: int, N: int, D: int, C: int, sb: int | None = None) -> dict:
    """The parameters of dsp_softmax for one head at a shape: the widths of the head, the exp scale of
    precision_bounds.py for scores of sb bits (a full range of +-50 nat; default: the scores of the head at this D),
    and the shifts that follow from n."""
    sb = score_bits(head, D) if sb is None else sb
    if N < 2 or N & (N - 1) or BKV < 1 or N % BKV or C % 8 or BKV % (C // 8) or (D * (C // 8)) % BKV:
        raise ValueError(f"shape S {S}, BKV {BKV}, N {N}, D {D}, C {C}")
    h = HEADS[head]
    ln = pb.log2n(N)
    so = max(0, pb.pv(PB, VB, N) - pb.OBITS)
    lb = pb.scale_bits(h["OB"], N, PB)
    csh, cc, ce = pb.conv_consts(pb.rho(sb, KE), KE, PB)
    return dict(S=S, BKV=BKV, N=N, D=D, C=C, OW=pb.pv(PB, VB, BKV), LN=ln, SO=so, FS=lb - 1 - (h["OB"] - VB) - so + PB + ln,
                SB=sb, OB=h["OB"], CSH=csh, CC=cc, CE=ce, Q=C // 8, TO=D * (C // 8) // BKV, LCB=lb)


def softmax(s, op, cfg: dict) -> dict:
    """dsp_softmax in integers. s: the scores, (blocks, rows, BKV). op: the o_part values, (blocks, rows, D). Each block:
    the maximum of the row rises or stays; the carry multiplies l and o by alpha of the rise; P of the block comes from
    the distance to the new maximum; l takes the sum of P and o takes the rounded o_part. Then the final scale.
    Returns P (blocks, rows, BKV), O (rows, D), and l, o and alpha (blocks, rows) for a manual check."""
    s, op = np.asarray(s, dtype=np.int64), np.asarray(op, dtype=np.int64)
    if s.ndim != 3 or op.ndim != 3 or s.shape[:2] != op.shape[:2] or s.shape[2] != cfg["BKV"] or op.shape[2] != cfg["D"] \
            or s.shape[0] != cfg["N"] // cfg["BKV"] or s.shape[1] != cfg["S"]:
        raise ValueError(f"scores {s.shape}, o_part {op.shape}: (blocks, rows, BKV) and (blocks, rows, D) of the shape")
    lim = 1 << (cfg["SB"] - 1)
    if s.size and (s.min() < -lim or s.max() >= lim):
        raise ValueError(f"a score outside {cfg['SB']} bits")
    cs, go, F = (cfg["CSH"], cfg["CC"], cfg["CE"]), cfg["SO"], PB
    half = (1 << go) >> 1
    l = np.zeros(s.shape[1], dtype=np.int64)
    o = np.zeros(op.shape[1:], dtype=np.int64)
    m = s[0].max(1)
    P, A = [], []
    for b in range(s.shape[0]):
        a = np.full(s.shape[1], 1 << F, dtype=np.int64)
        if b:
            mn = np.maximum(m, s[b].max(1))
            w, sat = pb.conv(mn - m, cs)
            m = mn
            a = np.where(sat, 0, pb.exp_unit(w, F, KE, 1 << F))
            l = (l * a + (1 << (F - 1))) >> F
            o = (o * a[:, None] + (1 << (F - 1))) >> F
        u, sat = pb.conv(m[:, None] - s[b], cs)
        p = np.where(sat, 0, pb.exp_unit(u, F, KE))
        l = l + p.sum(1)
        o = o + ((op[b] + half) >> go)
        P.append(p)
        A.append(a)
    O = pb.final_scale(l, o, go, cfg["OB"] - VB, cfg["LCB"], cfg["OB"], F, cfg["LN"])
    return dict(P=np.array(P), O=O, l=l, o=o, alpha=np.array(A))


def score_lsb_per_nat(sb: int) -> float:
    """The score LSBs in one nat, with the scale of precision_bounds.py: the full range of a score is +-50 nat."""
    return 2.0 ** (sb - 1) / pb.LOGIT_RANGE


# ---- the core (attention.v: attn_core) ------------------------------------------------------------------------------------
QK_BITS = {h: v["QB"] for h, v in HEADS.items()}    # bits of one Q and K value at the ports of the core


def core(Qm, Km, Vm, head: str, NSEQ: int, D: int, BKV: int = 16, R: int = 128, C: int = 64) -> dict:
    """attn_core in integers: for each softmax run (S query rows), the exact scores Q K^T, the softmax, o_part = P V
    of each block, and O. Qm, Km: NSEQ x D values of QK_BITS[head] bits. Vm: NSEQ x D int8. Returns O (NSEQ x D), the
    scores and P of each run, the softmax parameters cfg and the geometry g."""
    g = geometry(NSEQ, D, BKV, R, C)
    cfg = softmax_cfg(head, g["S"], BKV, NSEQ, D, g["I"])
    Qa, Ka, Va = (np.asarray(m, dtype=np.int64) for m in (Qm, Km, Vm))
    if Qa.shape != (NSEQ, D) or Ka.shape != (NSEQ, D) or Va.shape != (NSEQ, D):
        raise ValueError(f"Q {Qa.shape}, K {Ka.shape}, V {Va.shape}: each {NSEQ} x {D}")
    for name, m, bits in (("Q", Qa, QK_BITS[head]), ("K", Ka, QK_BITS[head]), ("V", Va, VB)):
        if m.min() < -(1 << (bits - 1)) or m.max() >= 1 << (bits - 1):
            raise ValueError(f"{name}: a value outside {bits} bits")
    S, B = g["S"], g["B"]
    O, s_all, p_all = [], [], []
    for r in range(g["RB"]):
        sc = Qa[r * S:(r + 1) * S] @ Ka.T                                       # (S, NSEQ), exact
        s = np.stack([sc[:, b * BKV:(b + 1) * BKV] for b in range(B)])
        P = softmax(s, np.zeros((B, S, D), dtype=np.int64), cfg)["P"]           # P does not depend on o_part
        op = np.stack([P[b] @ Va[b * BKV:(b + 1) * BKV] for b in range(B)])
        O.append(softmax(s, op, cfg)["O"])
        s_all.append(s)
        p_all.append(P)
    return dict(O=np.concatenate(O), s=s_all, P=p_all, cfg=cfg, g=g)


def float_core(Qm, Km, Vm, head: str, NSEQ: int, D: int) -> np.ndarray:
    """O of a float64 attention on the same integer Q, K and V, in LSB of V, with the score scale of the softmax."""
    Qa, Ka = np.asarray(Qm, dtype=np.int64), np.asarray(Km, dtype=np.int64)
    return pb.float_o(Qa @ Ka.T, np.asarray(Vm, dtype=np.float64), pb.rho(score_bits(head, D), KE), KE)


# ---- the head with the output projection (attention.v: dsp_attention_o, hybrid_attention_o) ------------------------------
def head(variant: str, p: dict, X, W3, Wo) -> dict:
    """A head in integers. X: NSEQ x DM int8 tokens. W3 = (Wq, Wk, Wv): DM x D int8. Wo: D x DM int8. p: NSEQ, DM, D,
    BKV, R, C. dsp: Q and K = sat13(X W >> (log2 DM - 5)), V = sat8(X W >> log2 DM), the core, and Y = sat8(O Wo >>
    (log2 D + 8)) with O of 16 bits. hybrid: Q, K, V and Y are the low byte of the crossbar projection
    (tb/check_attention.project), and the core has Q, K and O of 8 bits. Returns Q, K, V, O and Y."""
    import check_attention as ca                                       # tb/: the crossbar projection of the Hybrid head
    NSEQ, DM, D = p["NSEQ"], p["DM"], p["D"]
    if variant == "dsp":
        fq, fv, fo = proj_form("qk", DM), proj_form("v", DM), proj_form("out", D)
        Qm, Km = (proj(X, W, fq["SHIFT"], fq["CB"]) for W in W3[:2])
        Vm = proj(X, W3[2], fv["SHIFT"], fv["CB"])
    elif variant == "hybrid":
        Qm, Km, Vm = (ca.project("hybrid", X, W, p) for W in W3)
    else:
        raise ValueError(f"variant {variant!r}: dsp or hybrid")
    O = core(Qm, Km, Vm, variant, NSEQ, D, p["BKV"], p["R"], p["C"])["O"].tolist()
    Y = proj(O, Wo, fo["SHIFT"], fo["CB"]) if variant == "dsp" else ca.project("hybrid", O, Wo, dict(p, DM=D, D=DM))
    return dict(Q=Qm, K=Km, V=Vm, O=O, Y=Y)


# ---- the smallest case of each module, for a manual check ---------------------------------------------------------------
def show_proj() -> str:
    """The smallest projection: 2 rows, an inner dimension of 16, 4 columns, in the three forms."""
    rng = random.Random(5)
    out = []
    for form in ("qk", "v", "out"):
        f = proj_form(form, 16)
        X, W = rnd(2, 16, rng, f["AB"], 2), rnd(16, 4, rng, 8, 2)
        out.append(f"proj, form {form}: X of {f['AB']} bits, Y = sat(X W >> {f['SHIFT']}) to {f['CB']} bits")
        out += [f"  X[{m}] = {X[m]}" for m in range(2)]
        out += [f"  W[:, {j}] = {[W[k][j] for k in range(16)]}" for j in range(4)]
        out += [f"  sum[{m}] = {[sum(X[m][k] * W[k][j] for k in range(16)) for j in range(4)]}" for m in range(2)]
        out += [f"  Y[{m}] = {y}" for m, y in enumerate(proj(X, W, f["SHIFT"], f["CB"]))]
    return "\n".join(out)


def show_dimm() -> str:
    """The smallest DIMM: 2 rows of A, K = 8, 2 columns, in the three forms."""
    rng = random.Random(6)
    out = []
    for form in ("qk_hyb", "qk_dsp", "pv"):
        f = dimm_form(form)
        A = urnd(2, 8, rng, f["AB"]) if f["A_UNS"] else rnd(2, 8, rng, f["AB"])
        B = rnd(8, 2, rng, f["BB"])
        out.append(f"dimm, form {form}: A of {f['AB']} bits{' unsigned' if f['A_UNS'] else ''}, B of {f['BB']} bits, "
                   f"C = A B, the exact sum (the instance of the head: {f['OW']} bits)")
        out += [f"  A[{m}] = {A[m]}" for m in range(2)]
        out += [f"  B[:, {j}] = {[B[k][j] for k in range(8)]}" for j in range(2)]
        out += [f"  C[{m}] = {c}" for m, c in enumerate(dimm(A, B, f["OW"]))]
    return "\n".join(out)


def show_softmax() -> str:
    """The smallest softmax: 2 blocks of 4 keys, 2 rows, 2 columns of O, with the scores of the Hybrid head."""
    cfg = dict(softmax_cfg("hybrid", 8, 16, 32, 16, 64, sb=22), S=2, BKV=4, N=8, D=2, LN=3, SO=1, FS=10 - 1 - 1 + PB + 3, LCB=10)
    nat = score_lsb_per_nat(cfg["SB"])
    rng = random.Random(7)
    s = [[[int(rng.gauss(0, 2) * nat) for _ in range(4)] for _ in range(2)] for _ in range(2)]
    s[1][1][2] = int(6 * nat)                                          # the maximum of row 1 rises in block 1
    V = [[rng.randint(-128, 127) for _ in range(2)] for _ in range(8)]
    cs = (cfg["CSH"], cfg["CC"], cfg["CE"])
    r0 = softmax(s, np.zeros((2, 2, 2), dtype=np.int64), cfg)          # the first pass gives P; then o_part = P V
    op = [[[sum(int(r0["P"][b][r][k]) * V[4 * b + k][c] for k in range(4)) for c in range(2)] for r in range(2)] for b in range(2)]
    r = softmax(s, op, cfg)
    out = [f"softmax: {cfg['N']} keys in blocks of {cfg['BKV']}, scores of {cfg['SB']} bits ({nat:.0f} LSB = 1 nat), O of "
           f"{cfg['OB']} bits", f"  u = (cut(d) x {cs[1]} + 2^{cs[2] - 1}) >> {cs[2]}, cut(d) = (d + {(1 << cs[0]) >> 1}) >> {cs[0]}, "
           f"at most 2^18 - 1; P = 2^-u in {PB} bits; o_part rounded by {cfg['SO']} bits; final shift {cfg['FS']}"]
    for b in range(2):
        for q in range(2):
            out += [f"  block {b}, row {q}: scores {s[b][q]}", f"    alpha {int(r['alpha'][b][q])}, P {r['P'][b][q].tolist()}, "
                    f"o_part {op[b][q]}"]
    out += [f"  V = {V}"]
    for q in range(2):
        fl = pb.float_o(np.array([s[0][q] + s[1][q]]), np.array(V), pb.rho(cfg["SB"], KE), KE)[0]
        out.append(f"  row {q}: l {int(r['l'][q])}, o {r['o'][q].tolist()}, O {r['O'][q].tolist()}  (float64 softmax: "
                   f"{', '.join(f'{x:.3f}' for x in fl)})")
    return "\n".join(out)


def show_core() -> str:
    """The smallest core of each head: 32 tokens, d = 16, at a window of 16 (2 softmax runs, 2 blocks of 16 keys)."""
    out = []
    for head in ("dsp", "hybrid"):
        rng = random.Random(8)
        bits = QK_BITS[head]
        Qm, Km, Vm = rnd(32, 16, rng, bits), rnd(32, 16, rng, bits), rnd(32, 16, rng, 8)
        r = core(Qm, Km, Vm, head, 32, 16, 16, 16, 16)
        fl = float_core(Qm, Km, Vm, head, 32, 16)
        ob = r["cfg"]["OB"]
        out += [f"core, {head} head: 32 tokens, d 16; Q and K of {bits} bits, scores of {r['cfg']['SB']} bits, O of {ob} bits",
                f"  Q[0] = {Qm[0]}", f"  K[0] = {Km[0]}", f"  V[0] = {Vm[0]}",
                f"  scores of token 0 with keys 0 to 7: {r['s'][0][0][0][:8].tolist()}",
                f"  P of token 0 for keys 0 to 7: {r['P'][0][0][0][:8].tolist()}",
                f"  O[0] = {r['O'][0].tolist()}",
                f"  float64 O[0] x {1 << (ob - VB)} = {[round(float(x) * (1 << (ob - VB)), 1) for x in fl[0]]}",
                f"  the largest error of O against float64: {float(np.abs(r['O'] / 2.0 ** (ob - VB) - fl).max()):.3f} LSB of V"]
    return "\n".join(out)


def show_head(variant: str = "dsp") -> str:
    """The first token of the smallest head of the plan: 128 tokens, d_model 128, d 64, with the data of `sim head`."""
    p, X, W3, Wo = head_data(variant)
    r = head(variant, p, X, W3, Wo)
    return "\n".join([f"head, {variant}: {p['NSEQ']} tokens, d_model {p['DM']}, d {p['D']}, tiling {p['R']}x{p['C']}",
                      f"  X[0][:16] = {X[0][:16]}", f"  Wq[:16, 0] = {[W3[0][k][0] for k in range(16)]}",
                      f"  Q[0][:8] = {r['Q'][0][:8]}", f"  K[0][:8] = {r['K'][0][:8]}", f"  V[0][:8] = {r['V'][0][:8]}",
                      f"  O[0][:8] = {r['O'][0][:8]}", f"  Y[0][:16] = {r['Y'][0][:16]}"])


def head_data(variant: str, NSEQ: int = 128, DM: int = 128, D: int = 64, BKV: int = 16, R: int = 128, C: int = 64,
              seed: int = 11) -> tuple:
    """The shape and the random data of one head case: p, X, (Wq, Wk, Wv), Wo. X, Wq, Wk and Wv have 7 bits: the Q
    and K projections of the DSP-only head then use their 13 bits with few values at the limit, and the scores spread
    over some nats. Wo has 5 bits: few values of Y are at the limit."""
    rng = random.Random(seed)
    p = dict(NSEQ=NSEQ, DM=DM, D=D, BKV=BKV, R=R, C=C, OW=21, FS=7, CH=4)
    X = rnd(NSEQ, DM, rng, 8, 1)
    W3 = [rnd(DM, D, rng, 8, 1) for _ in range(3)]
    return p, X, W3, rnd(D, DM, rng, 8, 3)


SHOW = {"proj": show_proj, "dimm": show_dimm, "softmax": show_softmax, "core": show_core, "head": show_head}


def show(module: str) -> str:
    if module not in SHOW:
        raise ValueError(f"no reference for {module!r}: one of {sorted(SHOW)}")
    return SHOW[module]()
