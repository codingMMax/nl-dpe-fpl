"""head_ref.py — the integer reference of the attention core (design_notes.md, steps 6 and 7), the composition of its
modules' references: per run r (the S query rows of Q tile r) and key block b (BKV keys)
    scores = sat8((Q K^T) >> 5)               the QK DIMM's form (check_dimm.py), one int8 per (row, key)
    P, O   = check_softmax.model(scores, op)  the online softmax and its accumulator
    op     = P V, the exact block sums        the PV DIMM's raw OW-bit output: a P byte is unsigned (dsp_dimm's A_UNS),
                                              as the softmax's own row sums count it, the sum kept to OW signed bits
                                              (exact at OW = 21: |sum| <= 16 x 255 x 128 < 2^20)
check_core.py (step 6) calls core() with random Q, K, V; check_attention.py (step 7) calls it with the Q, K, V its
variant's projections give. Matrices are lists of rows of signed ints: Q, K, V are NSEQ x D, O is NSEQ x D."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import check_dimm  # noqa: E402   (sat8, words, hexline)
import check_softmax  # noqa: E402   (model, s8)

SHIFT = 5                                   # the QK DIMM's shift before sat8 (the DPE DIMM's NARROW)


def geometry(NSEQ, D, BKV=16, R=128, C=64):
    """The core's derived quantities at a shape (attn_core's parameters and localparams)."""
    I = min(R, C)
    S, Q = min(NSEQ, I), I // 8
    LN = NSEQ.bit_length() - 1
    if (1 << LN) != NSEQ or NSEQ % S or NSEQ % BKV or BKV % Q or D % Q or (D * Q) % BKV:
        raise ValueError(f"core shape NSEQ {NSEQ} D {D} BKV {BKV} at {R}x{C}: outside the core's domain")
    return dict(NSEQ=NSEQ, D=D, BKV=BKV, R=R, C=C, I=I, S=S, Q=Q, LN=LN, TO=D * Q // BKV, RB=NSEQ // S, B=NSEQ // BKV,
                WPR=BKV // Q, T=S * BKV // Q, NTQ=D // Q)


def scores(Qm, Km, r, g):
    """Run r's scores s[block][row][key] = sat8(sum_k Q[r S + row][k] K[block BKV + key][k] >> 5)."""
    S, BKV = g["S"], g["BKV"]
    return [[[check_dimm.sat8(sum(a * b for a, b in zip(Qm[r * S + m], Km[blk * BKV + n])) >> SHIFT) for n in range(BKV)]
             for m in range(S)] for blk in range(g["B"])]


def o_part(P, Vm, g, OW=21):
    """op[block][row][col] = sum_k P[block S + row][k] V[block BKV + k][col], wrapped to OW signed bits; P is the
    model's list of P rows (bytes 0..255, unsigned), block-major."""
    S, BKV, D = g["S"], g["BKV"], g["D"]
    half, full = 1 << (OW - 1), 1 << OW
    op = []
    for blk in range(g["B"]):
        cols = [[Vm[blk * BKV + k][c] for k in range(BKV)] for c in range(D)]       # the block's V, column-major
        rows = []
        for m in range(S):
            p = [v & 0xff for v in P[blk * S + m]]
            rows.append([(sum(a * b for a, b in zip(p, col)) + half) % full - half for col in cols])
        op.append(rows)
    return op


def core(Qm, Km, Vm, NSEQ, D, BKV=16, R=128, C=64, FS=7, OW=21):
    """The core's output for the matrices Q, K, V: dict(O = NSEQ rows of D int8, words = the O words in the order the
    core emits them (run, row, word; ints of TO bytes), s = the scores per run, P = the P rows per run, g = geometry).
    The model runs twice per run: P depends on the scores alone, and op is computed from that P."""
    g = geometry(NSEQ, D, BKV, R, C)
    S, LN, Q, TO = g["S"], g["LN"], g["Q"], g["TO"]
    if not (len(Qm) == len(Km) == len(Vm) == NSEQ and all(len(row) == D for M in (Qm, Km, Vm) for row in M)):
        raise ValueError(f"Q, K, V must be {NSEQ} x {D}")
    O, s_all, p_all = [], [], []
    zero = [[[0] * D for _ in range(S)] for _ in range(g["B"])]
    for r in range(g["RB"]):
        s = scores(Qm, Km, r, g)
        P, _ = check_softmax.model(s, zero, S, BKV, NSEQ, D, LN, LN, FS, Q, TO)
        _, Y = check_softmax.model(s, o_part(P, Vm, g, OW), S, BKV, NSEQ, D, LN, LN, FS, Q, TO)
        O += Y
        s_all.append(s)
        p_all.append(P)
    return dict(O=O, words=o_words(O, g), s=s_all, P=p_all, g=g)


def o_words(O, g):
    """The O rows as the core emits them: WPR words per row, word w = columns w TO .. w TO + TO - 1 as bytes."""
    TO = g["TO"]
    return [sum((row[w * TO + j] & 0xff) << (8 * j) for j in range(TO)) for row in O for w in range(g["D"] // TO)]


def row_words(M, g):
    """A Q, K or V matrix as the words of a row port: NTQ words of Q bytes per row, the first value at the low end."""
    return [w for row in M for w in check_dimm.words(row, g["Q"])]
