#!/usr/bin/env python3
"""mapping.py — the shapes of the study and the parameters of each block for each variant.

A head shape is (n, d_model, d). A name of dse/space.py or the numbers <n>x<d_model>x<d> select it.
The DPE side uses the mapping of stage 1 (sim/legacy headParams): S = min(n, I), B_kv = 16, N_E = d, N_EP = 2d,
N_EXP = 2, N_OC by the floor rule, P_PROJ = 1.
The DSP side uses the same tiling. A block of B_kv keys takes T = S B_kv / Q cycles, with Q = I/8 values in a word.
Thus a DSP block has as many lanes as the values it must give in one cycle. No DSP count is set by hand.
Other shapes: softmax SxNxD (the softmax and its accumulator alone), nl exp|log (the EXP/LOG unit alone).
The names of the generated files: proj_<head>, dimm_qk_<head>, dimm_pv_<head>, softmax_<head>, attention_<head>,
softmax_s<S>n<N>d<D>, nl_exp, nl_log.

  mapping.py [RxC] [shapes]     prints the blocks of each shape; shapes = names, numbers, or the word sweep
"""
from __future__ import annotations

import re
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent            # dsp_study/scripts/
STUDY = HERE.parent                                # dsp_study/
ROOT = STUDY.parent                                # the repository
for _p in (ROOT / "sim", ROOT / "rtl", ROOT / "dse"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from legacy.models.attentionHead import headParams, nOcFloor  # noqa: E402
from space import SHAPES  # noqa: E402  (dse/space.py: the six attention shapes)

BKV, P = 16, 8
SEED = 11
VARIANTS = ("dpe", "hybrid", "dsp")
HEAD_BLOCKS = ("dimm_qk", "dimm_pv", "softmax", "attention", "proj")
ATT_STATUS = dict(hybrid="ready", dsp="ready")     # the two head tops exist since 2026-11-10 (design_notes.md step 7)
T_CV = 10                 # the DIMM's converter pass period: windows on a channel start >= T_CV apart (rtl/spec/dimm.md §3)
OW, FS = 21, 7            # the DSP side's o_part width (exact 16-key sums of a byte and an int8) and final scale shift


def bkv_dsp(Q: int) -> int:
    """B_kv of the DSP DIMM and the DSP softmax (the Hybrid and DSP-only heads; exp.md D19). The DSP DIMM takes words of
    Q values and needs B_kv a multiple of Q: 16 as the DPE-based head where that holds (Q = 8, 16), Q where it does
    not (32 at C = 256). The DPE-based head keeps B_kv = 16 at each crossbar."""
    return BKV if BKV % Q == 0 else Q


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


HEADS = {slug(n): dict(title=n, n=ns, d_model=dm, d=d) for n, ns, dm, d in SHAPES}
SHAPE_NAMES = frozenset(HEADS)                      # the six named heads of dse/space.py
# the sweep of exp.md (2026-11-13): sequence length x d_model at d_head 64, as numeric head shapes
SWEEP = tuple(f"{n}x{dm}x64" for dm in (128, 192, 768) for n in (128, 256, 512, 1024, 2048))


def head_name(shape: str) -> str:
    """A head's name from the command line: a name of HEADS, or the numbers <n>x<d_model>x<d> (exp.md section 3). Numbers
    equal to a named head give that name, so its runs are found again; new numbers are registered under the string
    itself, which then names the run folders (attention_256x768x64). Anything else is returned as it is."""
    m = re.fullmatch(r"(\d+)x(\d+)x(\d+)", shape)
    if shape in HEADS or not m:
        return shape
    n, dm, d = map(int, m.groups())
    for name, h in HEADS.items():
        if (h["n"], h["d_model"], h["d"]) == (n, dm, d):
            return name
    _check(f"head {shape}", [
        (n >= BKV and n % BKV == 0, f"n a multiple of B_kv = {BKV}"),
        (_pow2(d) and d >= 8, "d a power of two >= 8"),
        (dm >= 4 and dm % 4 == 0, "d_model a multiple of 4 (DSP chains of 4)"),
    ])
    HEADS[shape] = dict(title=f"({n}, {dm}, {d})", n=n, d_model=dm, d=d)
    return shape


def shapes_arg(arg: str | None) -> list:
    """A --shapes value: comma-separated head names or numbers, the word sweep (exp.md's 15 shapes), default the six."""
    if not arg:
        return [n for n in HEADS if n in SHAPE_NAMES]
    return [head_name(x) for part in arg.split(",") for x in (SWEEP if part == "sweep" else (part,))]


def parse_dpe(s: str) -> tuple:
    m = re.fullmatch(r"(\d+)x(\d+)", s)
    if not m:
        raise ValueError(f"crossbar {s!r}: want RxC, e.g. 128x64")
    R, C = int(m.group(1)), int(m.group(2))
    if C > R:
        raise ValueError(f"crossbar {s}: C <= R in this study")
    return R, C


def _pow2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def _clog2(x: int) -> int:
    return max(0, (int(x) - 1).bit_length())


def _log2(x: int) -> int:
    if not _pow2(x):
        raise ValueError(f"{x} is not a power of two")
    return x.bit_length() - 1


def _check(what: str, rules: list) -> None:
    bad = [m for ok, m in rules if not ok]
    if bad:
        raise ValueError(f"{what}: " + "; ".join(bad))


# ---- the DPE DIMM: its parameters plus the byte wrapper's credit settings ---------------------------------------------
def dimm_dpe(p: dict) -> dict:
    """dimm_tile_top's parameters plus the byte wrapper's credits (rtl/spec/dimm.md §3, §5): a row-frame A port credits
    a group of NB = I/N rows (CAP 2 groups), a window-frame A port credits a matrix of M/A_ROWS windows (CAP A_SLOTS),
    B with TRANS_B credits a matrix of N rows (CAP 2), B without credits a row (4 per channel)."""
    I = min(p["R"], p["C"])
    if p["A_FRAME"] == 0:
        a_cru, a_cr0 = I // p["N"], 2 * (I // p["N"])
    else:
        wpma = p["M"] // p["A_ROWS"]
        a_cru, a_cr0 = wpma, p["A_SLOTS"] * wpma
    if p["TRANS_B"]:
        b_cru, b_cr0 = p["N"], 2 * p["N"]
    else:
        b_cru, b_cr0 = 1, 4 * p["B_CH"]
    return dict(p, A_CR0=a_cr0, A_CRU=a_cru, B_CR0=b_cr0, B_CRU=b_cru, T_CV=T_CV)


def expected_dimm(p: dict) -> int:
    """The DIMM's crossbars: the engines plus a LOG converter per int8 channel (dse/vtr/smoke.py)."""
    return p["N_E"] + (p["A_CH"] if p["A_DOM"] == 0 else 0) + (p["B_CH"] if p["B_DOM"] == 0 else 0)


def _dimm_stream(M: int, K: int, N: int, TN: int, Q: int, A_SLOTS: int, B_SLOTS: int, TRANS_B: int, SHIFT: int, OW: int,
                 CH: int = 4, A_UNS: int = 0, CPW: int = 1) -> dict:
    """A head's DIMM instance on the streaming DSP DIMM (dsp/dimm.v, design_notes.md step 3): the lanes by the slot
    rule, A matrices in slots or streamed (A_SLOTS 0), B blocks in slots, int8 output (OW 0) or the raw OW-bit sum; A
    values int8, or unsigned bytes with A_UNS (the PV instance's P); CPW stream words of a B row per memory word (the
    block copy in RW / CPW cycles; 2 = the half-row copy)."""
    _check(f"dsp dimm [{M}, {K}, {N}] TN {TN}", [
        (K % 8 == 0 and K % (4 * CH) == 0 and K % Q == 0 and Q % 4 == 0, "whole words and chains"),
        (N % TN == 0 and _pow2(TN) and _pow2(N // TN), "N = TN x a power of two, TN a power of two"),
        (_pow2(M) and M >= 2 and K * N <= 2048, "M a power of two >= 2, the block registers at most 2 KB"),
    ])
    p = dict(M=M, K=K, N=N, TN=TN, CH=CH, Q=Q, A_SLOTS=A_SLOTS, B_SLOTS=B_SLOTS, TRANS_B=TRANS_B, SHIFT=SHIFT, OW=OW,
             A_UNS=A_UNS, CPW=CPW)
    return dict(params=p, expected=dict(dpe=0, dsp=TN * (K // 4)), status="ready")


def _softmax_dpe(S: int, N: int, D: int, R: int, C: int) -> dict:
    LN = _log2(N)
    N_OC = nOcFloor(S, D, R, C, BKV)
    p = dict(S=S, BKV=BKV, N=N, D=D, R=R, C=C, P=P, N_EXP=2, N_OC=N_OC, S_CH=1, P_CH=2 * D // BKV, VWP=9 + _log2(BKV),
             SO=LN, LN=LN)
    return dict(params=p, expected=dict(dpe=2 + 2 + 2 * N_OC, dsp=0), status="ready")


def _softmax_dsp(S: int, N: int, D: int, R: int, C: int) -> dict:
    """The softmax kernel on DSPs (dsp/softmax.v = hybrid/softmax.v): EXP and LOG in CLB tables, no crossbar."""
    Q, LN = min(R, C) // 8, _log2(N)
    bk = bkv_dsp(Q)
    p = dict(S=S, BKV=bk, N=N, D=D, C=C, OW=OW, LN=LN, SO=LN, FS=FS)
    return dict(params=p, expected=dict(dpe=0, dsp=D * Q // bk + 1), status="ready")


def core_pcw(NSEQ: int, D: int, Q: int, S: int, CH: int = 4) -> int:
    """attn_core's rule for its PV DIMM's copy width (dsp_dimm's CPW; dsp/attention.v, localparam PCW). The softmax
    cannot wait and the PV DIMM cannot be given a lead, so at a run's last key block the PV DIMM's lag
    (B - 1)(NTQ / PCW - 1) must fit in the o_part slack T - PVD, PVD = CH + 12. The smallest width that fits; 0: none
    does."""
    bk = bkv_dsp(Q)
    B, NTQ, T = NSEQ // bk, D // Q, S * bk // Q
    pvd = 12 + CH
    for c in (1, 2, 4, 8):
        if NTQ % c == 0 and (B - 1) * (NTQ // c - 1) + pvd <= T:
            return c
    return 0


SF_DEPTH, PF_DEPTH, OF_DEPTH = 256, 128, 256      # attn_core's FIFO depths (its parameter defaults; the heads pass none)
RPC = dict(hybrid=10, dsp=0)                       # attn_core's RPC as each head sets it: cycles per row when the head
                                                   # gives its rows slower than the core's pace rule (the GEMM on
                                                   # crossbars: one row in 10 cycles)


def core_sizes(variant: str, NSEQ: int, D: int, Q: int, S: int, CH: int = 4, rpc: int | None = None) -> dict:
    """attn_core's derived sizes (dsp/attention.v, 2026-11-13, exp.md D8: deeper FIFOs at long sequences): LAG, the QK
    DIMM's lag at a run's last block; LEAD, the score words before a run starts; LEAD0, run 0's (larger when the rows
    arrive slower than the softmax takes them); SFD, the scores FIFO as built; LAGP, the PV DIMM's lag (the P backlog)."""
    bk = bkv_dsp(Q)
    B, NTQ, T = NSEQ // bk, D // Q, S * bk // Q
    rpc = RPC[variant] if rpc is None else rpc      # the core alone (tb/check_core.py) sets its own
    lag = (B - 1) * (NTQ - 1)
    lead = lag + 15
    m0 = B - ((B - 1) * T) // (bk * rpc if rpc > 0 else 1) + 1
    lead0 = lead if rpc * (NSEQ - S) <= (B - 1) * (T + NTQ - 1) + 15 else m0 * T
    lmax = max(lead, lead0)
    sfd = 1 << (lmax + T - 1).bit_length() if lmax + T > SF_DEPTH else SF_DEPTH     # the lead and one more block
    pcw = core_pcw(NSEQ, D, Q, S, CH)
    ofd = max(OF_DEPTH, 2 * T) if variant == "hybrid" else OF_DEPTH    # the Hybrid top gives the core its o_part FIFO (D19)
    return dict(B=B, NTQ=NTQ, T=T, BKV=bk, LAG=lag, LEAD=lead, LEAD0=lead0, SFD=sfd, OFD=ofd, PCW=pcw,
                LAGP=(B - 1) * (NTQ // max(pcw, 1) - 1))


def core_guard(variant: str, NSEQ: int, D: int, Q: int, S: int, CH: int = 4, rpc: int | None = None) -> list:
    """attn_core's domain guard on the terms that move with the shape (dsp/attention.v, g_bad_param), as the reasons
    it fails; empty inside the domain."""
    z = core_sizes(variant, NSEQ, D, Q, S, CH, rpc)
    bad = []
    if z["SFD"] < 2 * z["T"] or z["OFD"] < 2 * z["T"]:
        bad.append(f"a FIFO holds less than two blocks (2 T = {2 * z['T']})")
    if z["PCW"] == 0:
        bad.append("no PV copy width keeps the PV DIMM inside the softmax's slots")
    elif PF_DEPTH < z["LAGP"]:
        bad.append(f"the P FIFO ({PF_DEPTH} words) is smaller than the PV DIMM's lag ({z['LAGP']})")
    if z["LEAD0"] < z["LAG"]:
        bad.append("run 0's lead is under the QK DIMM's lag")
    return bad


def _core_status(variant: str, NSEQ: int, D: int, Q: int, S: int, CH: int = 4) -> str:
    """A hybrid or DSP-based head's status: ready inside attn_core's domain (core_guard)."""
    bad = core_guard(variant, NSEQ, D, Q, S, CH)
    if bad:
        return "outside the core's domain (attn_core's guard): " + "; ".join(bad)
    return ATT_STATUS[variant]


def dsp_o_guard(DM: int, D: int, Q: int) -> str | None:
    """dsp_attention_o's guard on d_model (dsp/attention.v, g_bad_param; exp.md D25): the output projection is PO
    instances of NI columns, NI = the largest power of two that divides d_model, PO = d_model / NI (odd). NI must be 2
    or more and Q NI a multiple of D. The reason of a stop, or None inside the domain."""
    NI = DM & -DM
    if NI < 2 or (Q * NI) % D:
        return (f"outside the DSP-only top's domain (dsp_attention_o's guard): d_model {DM} gives output projection "
                f"instances of NI = {NI} columns, and Q NI must be a multiple of d = {D}")
    return None


def _block(block: str, size: str, point: str, title: str, shape: dict, R: int, C: int, variants: dict) -> dict:
    return dict(block=block, size=size, point=point, title=title, shape=shape, R=R, C=C, variants=variants)


# ---- a head's blocks -------------------------------------------------------------------------------------------------
def head(name: str, R: int, C: int) -> dict:
    """The four blocks of one head shape at R x C, every variant's parameters, plus the head's own numbers."""
    if name not in HEADS:
        raise ValueError(f"unknown head {name!r}; one of {', '.join(HEADS)}")
    h = HEADS[name]
    hp = headParams(h["n"], h["d_model"], h["d"], R, C, P_PROJ=1)
    I, S, D = hp.I, hp.S, hp.D
    Q = I // 8
    bk = bkv_dsp(Q)                                 # the B_kv of the DSP side (D19); the DPE side keeps hp.BKV = 16
    _check(f"head {name} at {R}x{C}", [((D * Q) % bk == 0, "whole accumulator lanes (D Q / B_kv)"),
                                        (hp.NSEQ % bk == 0 and hp.NSEQ // bk >= 2, f"two or more key blocks of {bk}")])
    T = S * bk // Q
    qk, pv = dimm_dpe(asdict(hp.qk)), dimm_dpe(asdict(hp.pv))
    # the DSP DIMM instances (common/dsp_dimm.v): QK holds the runs' Q tiles (RB slots) and the key blocks (B slots),
    # Q lanes, int8 scores after the DPE's shift (NARROW 5); PV streams the P rows, holds the V blocks, D Q / B_kv
    # lanes, the raw 21-bit sums the softmax accumulates, a P byte unsigned (A_UNS) as the softmax sums it
    dsp_qk = _dimm_stream(S, D, bk, Q, Q, hp.RB, hp.NSEQ // bk, 1, 5, 0)
    dsp_pv = _dimm_stream(S, bk, D, D * Q // bk, Q, 0, hp.NSEQ // bk, 0, 0, OW, A_UNS=1)
    hp_point = dict(NSEQ=hp.NSEQ, DM=hp.DM, D=hp.D, BKV=hp.BKV, R=hp.R, C=hp.C, P=hp.P, N_EXP=hp.N_EXP, N_E=hp.N_E,
                    N_EP=hp.N_EP, N_OC=hp.N_OC, P_PROJ=hp.P_PROJ, X_S=hp.X_S)
    # one projection (design_notes.md step 4): the DPE GEMM (planes; V H crossbars; the DPE-based and the Hybrid head
    # both use it: hybrid/proj.v = dpe/proj.v), the DSP GEMM with W in memory for the DSP-based head (2 d_model DSPs)
    gp = asdict(hp.gemm)
    n_gemm = -(-gp["K"] // R) * -(-gp["N"] // C)
    proj_dpe = dict(params=gp, expected=dict(dpe=n_gemm, dsp=0), status="ready")
    proj_hyb = dict(proj_dpe)
    proj_dsp = dict(params=dict(NTOK=hp.NSEQ, DM=hp.DM, D=D, TN=Q, CH=4, SHIFT=_clog2(hp.DM), Q=Q),
                    expected=dict(dpe=0, dsp=Q * (hp.DM // 4)), status="ready")
    # the hybrid and DSP-based heads (design_notes.md steps 6, 7): three projections + the attention core (the QK and PV
    # DSP DIMMs and the DSP softmax). Both tops take these parameters; S, Q, LN, TO, V, ROWS_X, XW are derived inside.
    # Crossbars: the hybrid's 3 projections. DSPs: the core's two DIMMs and softmax lanes, plus the DSP head's three
    # projections. pv_cpw: the copy width attn_core gives its PV DIMM at this shape (core_pcw).
    att = dict(NSEQ=hp.NSEQ, DM=hp.DM, D=D, BKV=bk, R=R, C=C, OW=OW, FS=FS, CH=4)
    core_dsp = dsp_qk["expected"]["dsp"] + dsp_pv["expected"]["dsp"] + D * Q // bk + 1
    # the head with the output projection (design_notes.md): one more projection with the sizes exchanged, K = d and
    # N = d_model. Crossbars: + ceil(d_model / C) column tiles (hybrid). DSPs: + Q d_model / 4, the DSPs of one Q, K or V
    # projection (dsp). The DPE-based top (dpe_attention_o) adds the same column tiles to att_head.
    # The K and V block memories of the two DIMMs are in the head: a build has the memory blocks of the K and V rows
    # of its n (exp.md section 4, D11).
    h_o = -(-hp.DM // C)
    att_o = dict(
        dpe=dict(params=dict(hp_point), expected=dict(dpe=hp.nXbar + h_o, dsp=0), status="ready"),
        hybrid=dict(params=dict(att), expected=dict(dpe=3 * n_gemm + h_o, dsp=core_dsp),
                    status=_core_status("hybrid", hp.NSEQ, D, Q, S), pv_cpw=core_pcw(hp.NSEQ, D, Q, S)),
        dsp=dict(params=dict(att), expected=dict(dpe=0, dsp=3 * proj_dsp["expected"]["dsp"] + core_dsp + Q * hp.DM // 4),
                 status=dsp_o_guard(hp.DM, D, Q) or _core_status("dsp", hp.NSEQ, D, Q, S), pv_cpw=core_pcw(hp.NSEQ, D, Q, S)))
    blocks = {
        "dimm_qk": _block("dimm_qk", name, f"qk_{name}", h["title"], dict(M=S, K=D, N=BKV), R, C, dict(
            dpe=dict(params=qk, expected=dict(dpe=expected_dimm(qk), dsp=0), status="ready"),
            hybrid=dsp_qk, dsp=dsp_qk)),            # hybrid/dimm.v is the DSP DIMM
        "dimm_pv": _block("dimm_pv", name, f"pv_{name}", h["title"], dict(M=S, K=BKV, N=D), R, C, dict(
            dpe=dict(params=pv, expected=dict(dpe=expected_dimm(pv), dsp=0), status="ready"),
            hybrid=dsp_pv, dsp=dsp_pv)),            # hybrid/dimm.v is the DSP DIMM
        "softmax": _block("softmax", name, name, h["title"], dict(S=S, N=hp.NSEQ, D=D), R, C, dict(
            dpe=_softmax_dpe(S, hp.NSEQ, D, R, C), hybrid=_softmax_dsp(S, hp.NSEQ, D, R, C),
            dsp=_softmax_dsp(S, hp.NSEQ, D, R, C))),
        "proj": _block("proj", name, name, h["title"], dict(n=hp.NSEQ, d_model=hp.DM, d=D), R, C, dict(
            dpe=proj_dpe, hybrid=proj_hyb, dsp=proj_dsp)),
        "attention": _block("attention", name, name, h["title"], dict(n=hp.NSEQ, d_model=hp.DM, d=D), R, C, dict(
            dpe=dict(params=hp_point, expected=dict(dpe=hp.nXbar, dsp=0), status="ready"),
            hybrid=dict(params=att, expected=dict(dpe=3 * n_gemm, dsp=core_dsp),
                        status=_core_status("hybrid", hp.NSEQ, D, Q, S), pv_cpw=core_pcw(hp.NSEQ, D, Q, S)),
            dsp=dict(params=att, expected=dict(dpe=0, dsp=3 * proj_dsp["expected"]["dsp"] + core_dsp),
                     status=_core_status("dsp", hp.NSEQ, D, Q, S), pv_cpw=core_pcw(hp.NSEQ, D, Q, S)))),
        "attention_o": _block("attention_o", name, name, h["title"], dict(n=hp.NSEQ, d_model=hp.DM, d=D), R, C, att_o),
    }
    return dict(name=name, title=h["title"], n=hp.NSEQ, d_model=hp.DM, d=D, R=R, C=C, I=I, S=S, Q=Q, T=T,
                bkv=dict(dpe=hp.BKV, hybrid=bk, dsp=bk), hp=hp, blocks=blocks)


# ---- standalone shapes ----------------------------------------------------------------------------------------------
def softmax(S: int, N: int, D: int, R: int, C: int) -> dict:
    """One online softmax + accumulator (S rows, N keys in blocks of B_kv, D columns) alone."""
    I = min(R, C)
    Q = I // 8
    _check(f"softmax ({S}, {N}, {D})", [
        (_pow2(S) and 8 <= S <= I, f"S a power of two, 8 <= S <= {I}"),
        (_pow2(D) and D <= I and (S * D) % I == 0, f"D a power of two, D <= {I}, I | S D"),
        (N % BKV == 0 and N // BKV >= 2 and S * BKV >= I, f"N a multiple of {BKV}, at least 2 blocks, S B_kv >= {I}"),
        (BKV % Q == 0 and (D * Q) % BKV == 0, "whole words per row and whole accumulator lanes"),
    ])
    size = f"s{S}n{N}d{D}"
    return _block("softmax", size, size, f"({S}, {N}, {D})", dict(S=S, N=N, D=D), R, C, dict(
        dpe=_softmax_dpe(S, N, D, R, C), hybrid=_softmax_dsp(S, N, D, R, C),
        dsp=_softmax_dsp(S, N, D, R, C)))


def nl(form: str, R: int, C: int) -> dict:
    """The EXP/LOG unit alone (design_notes.md, step 1): one window of E = I values; the crossbar unit nl_acam (the
    DPE-based implementation; no head uses this block) vs Q CLB tables nl_clb (DSP-based). MODE = the
    nl_dpe_control code."""
    if form not in ("exp", "log"):
        raise ValueError("nl: the form is exp or log")
    I = min(R, C)
    Q = I // 8
    MODE = 2 if form == "exp" else 3
    xbar = dict(params=dict(E=I, Q=Q, MODE=MODE, R=R, C=C), expected=dict(dpe=1, dsp=0), status="ready")
    clb = dict(params=dict(E=I, Q=Q, MODE=MODE), expected=dict(dpe=0, dsp=0), status="ready")
    return _block("nl", form, form, form.upper(), dict(E=I, form=form), R, C, dict(dpe=xbar, hybrid=xbar, dsp=clb))    # hybrid/nl.v is the crossbar unit


def resolve(block: str, shape: str, R: int, C: int) -> dict:
    """A block at a shape: a head block (proj, dimm_qk, dimm_pv, softmax, attention) with a head name or, for every
    head block but the softmax, the head's numbers <n>x<d_model>x<d>; or a standalone block (softmax SxNxD, nl
    exp|log). Three numbers after `softmax` stay the standalone softmax (S, N, D)."""
    dims = re.fullmatch(r"(\d+)x(\d+)x(\d+)", shape)
    if block in HEAD_BLOCKS + ("attention_o",) and block != "softmax":
        shape = head_name(shape)
    if block in HEAD_BLOCKS + ("attention_o",) and shape in HEADS:
        return head(shape, R, C)["blocks"][block]
    if block == "softmax" and dims:
        return softmax(*map(int, dims.groups()), R, C)
    if block == "nl" and shape in ("exp", "log"):
        return nl(shape, R, C)
    raise ValueError(f"no block {block!r} at shape {shape!r}: a head block with a head name "
                     f"({', '.join(HEADS)}), softmax SxNxD, or nl exp|log")


if __name__ == "__main__":
    # mapping.py [RxC] [shapes]: shapes = comma-separated names or <n>x<d_model>x<d>, or the word sweep
    R, C = parse_dpe(sys.argv[1] if len(sys.argv) > 1 else "128x64")
    for name in shapes_arg(sys.argv[2] if len(sys.argv) > 2 else None):
        hd = head(name, R, C)
        print(f"{name}: n {hd['n']} d_model {hd['d_model']} d {hd['d']} | I {hd['I']} S {hd['S']} Q {hd['Q']} T {hd['T']}")
        for b, blk in hd["blocks"].items():
            print(f"  {b:<10} shape {blk['shape']}  " + "  ".join(
                f"{v}: {blk['variants'][v]['expected']} {blk['variants'][v]['status']}"
                + (f" (PV copy width {blk['variants'][v]['pv_cpw']})" if 'pv_cpw' in blk['variants'][v] else "")
                for v in VARIANTS))
