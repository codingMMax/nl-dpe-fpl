#!/usr/bin/env python3
"""check_attention.py — runs the Hybrid head or the DSP-only head in iverilog and checks each word of O.

Reference: the projection of the variant on the token rows (Hybrid: trunc8(X W); DSP-only: sat8(X W >> SHIFT)),
then head_ref.core(Q, K, V).
A case also fails on a wrong event order, on a FIFO event that the testbench counts, on a crossbar error flag, on a
Hybrid token burst that starts without x_rdy, and on a reset that did not land in a run.
It prints one line for each case: the words, the wrong words, the cycles start -> done, the start of each softmax
run, and the FIFO monitors.
The Hybrid head takes token plane words, as the DPE-based head. It simulates on rtl/sim/gemm_top.v and
rtl/sim/dpe_nldpe.v with -DSIM (hybrid/proj.v is the VTR text of gemm_top). Testbench: tb_attention.v.
Run time: about 2 minutes for the Hybrid set and 14 minutes for the DSP-only set, at --jobs 14.

  check_attention.py [--variant hybrid|dsp] [--jobs 8] [--only NAME,NAME] [--skip NAME,NAME] [--list] [--json FILE]
  check_attention.py --variant V --NSEQ 128 --DM 128 --D 64 [--BKV 16 --R 128 --C 64 --seed 11 --out DIR]
"""
import argparse
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parent
WORK = STUDY / "work" / "tb" / "attention_cases"
TMP = STUDY / "work" / "tmp"                 # iverilog's temporary files stay under work/ (as scripts/run.py sets it)
TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(TMP))
VARIANTS = ("hybrid", "dsp")
# a head's file and the files of its folder that hold the modules it instantiates (2026-11-13)
# (the Hybrid head: proj.v is the VTR text of gemm_top; a simulation compiles its simulation twin from rtl/sim)
HYBRID_SRC = [STUDY / "hybrid" / f for f in ("softmax.v", "dimm.v", "attention.v")] \
    + [ROOT / "rtl" / "sim" / "gemm_top.v", ROOT / "rtl" / "sim" / "dpe_nldpe.v"]
DSP_SRC = [STUDY / "dsp" / f for f in ("softmax.v", "dimm.v", "proj.v", "attention.v")]
PARAMS = ("NSEQ", "DM", "D", "BKV", "R", "C", "OW", "FS", "CH")
DONE_LAT = 4                                 # done after the last O word: the softmax's own done 3 after, the core's 1 later
GUARD = "_parameters_outside_domain"         # the modules the domain guards instantiate end in this
sys.dont_write_bytecode = True
for _p in (HERE, ROOT / "rtl" / "oracle"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np  # noqa: E402
import framing  # noqa: E402
import gemm_ref  # noqa: E402   (rtl/oracle: compute_gemm)
import head_ref  # noqa: E402


def hexint(s):
    try:
        return int(s, 16)
    except ValueError:
        return -1                    # an x/z word: never equal to a reference word


# ---- the reference ---------------------------------------------------------------------------------------------------
def shift_of(DM):
    """The DSP projection's shift, dsp_attention's default: ceil(log2 DM)."""
    return (DM - 1).bit_length()


def project(variant, X, W, p):
    """One projection of the token rows: X is NSEQ x DM, W is DM x D, int8; the result NSEQ x D int8 as lists.
    hybrid: trunc8(X W), the low byte of the exact dot product, from rtl/oracle/gemm_ref.compute_gemm (the V row tiles'
    REGULAR bytes through the mod-256 tree) and checked here against the plain product. dsp: sat8(X W >> SHIFT)."""
    exact = np.array(X, dtype=np.int64) @ np.array(W, dtype=np.int64)
    if variant == "hybrid":
        Y = gemm_ref.compute_gemm(np.array(W, dtype=np.int8), np.array(X, dtype=np.int8), p["R"], p["C"])[1].astype(np.int64)
        if not np.array_equal(Y, ((exact & 0xff) ^ 0x80) - 0x80):
            raise AssertionError("gemm_ref.compute_gemm is not trunc8 of the exact product")
    else:
        Y = np.clip(exact >> shift_of(p["DM"]), -128, 127)
    return [[int(v) for v in row] for row in Y]


def reference(variant, p, X, Wq, Wk, Wv):
    """The head's output: dict(words = the O words in emission order, O, Q, K, V)."""
    Qm, Km, Vm = (project(variant, X, W, p) for W in (Wq, Wk, Wv))
    ref = head_ref.core(Qm, Km, Vm, p["NSEQ"], p["D"], p["BKV"], p["R"], p["C"], p["FS"], p["OW"])
    return dict(words=ref["words"], O=ref["O"], Q=Qm, K=Km, V=Vm)


# ---- the stimulus files ----------------------------------------------------------------------------------------------
def token_width(variant, p):
    """Bits per token word: the hybrid's projection window V ROWS_X (zero past DM), the DSP head's DM."""
    if variant == "dsp":
        return p["DM"]
    V = -(-p["DM"] // p["R"])
    return V * (p["R"] if V > 1 else p["DM"])


def token_words(variant, X, p):
    """The token rows as the x port takes them, 8 words per row. Hybrid: 8 plane words (word b has bit b of element k
    at bit k; elements DM .. XW - 1 are 0), as att_head takes them. DSP-only: 8 value words, the row's first XW/8 bytes
    in the first word."""
    XW = token_width(variant, p)
    frame = framing.planes if variant == "hybrid" else framing.values
    return [w for row in X for w in frame([v & 0xff for v in row] + [0] * (XW - p["DM"]))]


def tile_bytes(W, p):
    """A projection's V crossbar tiles as bytes, tile v row-major (H = 1): tile v holds rows
    v R .. of W in its first D columns, zero past DM and D."""
    DM, D, R, C = p["DM"], p["D"], p["R"], p["C"]
    return [W[v * R + r][c] & 0xff if v * R + r < DM and c < D else 0
            for v in range(-(-DM // R)) for r in range(R) for c in range(C)]


def weight_words(W, p):
    """A matrix as w.hex holds it for the DSP head: its D columns in order, each DM bytes as 8 value words of DM bits.
    The testbench puts these columns in the weight BRAMs at time zero."""
    return [w for j in range(p["D"]) for w in framing.values([W[k][j] & 0xff for k in range(p["DM"])])]


def write_inputs(d, variant, p, X, W3, X2=None):
    XW = token_width(variant, p)
    (d / "x.hex").write_text("".join(framing.hexline(w, XW) + "\n" for w in token_words(variant, X, p)))
    if X2 is not None:
        (d / "x2.hex").write_text("".join(framing.hexline(w, XW) + "\n" for w in token_words(variant, X2, p)))
    if variant == "hybrid":
        for nm, W in zip(("wq", "wk", "wv"), W3):
            (d / f"{nm}.hex").write_text("".join(f"{b:02x}\n" for b in tile_bytes(W, p)))
    else:
        (d / "w.hex").write_text("".join(framing.hexline(w, p["DM"]) + "\n" for W in W3 for w in weight_words(W, p)))


# ---- one case ----------------------------------------------------------------------------------------------------------
# where a reset must have hit: n = the events of the run it cut short, counted; k = the words taken by then (tokens: token
# words, y: the Q projection's output words, rows: the core's Q row words); g = the words per unit (PR: projection words
# per core word, NTQ: core words per row)
LANDINGS = {
    None: lambda n, k, g: True,
    "tokens": lambda n, k, g: n["t"] >= 1 and n["x"] == 0 and k["tokens"] % 8 != 0,     # a token row cut in two
    "pack": lambda n, k, g: n["t"] >= 1 and n["x"] == 0 and k["y"] % g["PR"] != 0,       # hybrid: a packed word cut in two
    "gemm": lambda n, k, g: n["p"] == 1 and n["g"] == 0 and n["f"] == 0,                # DSP: the projections' GEMMs running
    "rows": lambda n, k, g: n["f"] == 1 and n["l"] == 0 and k["rows"] % g["NTQ"] != 0,   # a row into the core cut in two
    "run0": lambda n, k, g: n["m"] == 1 and n["d"] == 0,                                # in the first softmax run
    "run1": lambda n, k, g: n["m"] == 2 and n["d"] == 0,                                # in the second
}


def case(name, variant, p, X, W3, xgaps=0, start_at=0, rows_at=1, pause_at=0, pause=0, xhold=0, start_again=0,
         reset_after=0, reset_len=2, second=None, landing=None, expect=None, out=None, src=None, quiet=False):
    """One case through iverilog. p: the head's parameters (PARAMS); X: NSEQ x DM, W3 = (Wq, Wk, Wv): DM x D, ints in
    -128..127. xgaps: idle cycles between token words; start_at, rows_at: the cycles of start and of the
    first token word; pause_at, pause: one pause of `pause` cycles before token word pause_at; xhold (DSP): x_v stays
    high on a poison word after the pass; start_again: a second start pulse that many cycles after the first.
    reset_after > 0: a reset that many cycles after start, reset_len cycles long, then start and the tokens again on
    second (X2), whose O must be exactly what follows; the weights stay (the hybrid's crossbars are preloaded again, the
    DSP head's BRAMs are loaded one time, at time zero, and a reset must not change them); landing names where the reset
    must have hit (LANDINGS). expect = "starved": the case passes when the
    monitors count a starved softmax read (the token pace broken on purpose; the words are not compared, and the run may
    end in the testbench's stall watchdog); expect = "domain": it passes when a domain guard refuses the elaboration.
    src (DSP only): the Verilog files holding dsp_attention (default dsp/attention.v); the hybrid always compiles
    hybrid/attention.v with the rtl sim twins. Returns the counts and cycles; wrong = 0 is a pass."""
    if variant not in VARIANTS:
        raise ValueError(f"variant {variant!r}: hybrid or dsp")
    NSEQ, DM, D, BKV, R, C, OW, FS, CH = (p[k] for k in PARAMS)
    d = Path(out) if out else WORK / f"{name}_{variant}"
    res = dict(name=name, variant=variant, **{k: p[k] for k in PARAMS}, dir=str(d), log=str(d / "iverilog.log"),
               expect=expect)
    feed = "".join([" xgaps" if xgaps else "", f" start@{start_at}" if start_at else "",
                    f" tokens@{rows_at}" if rows_at != 1 else "", f" pause {pause}@{pause_at}" if pause else "",
                    " xhold" if xhold else "", f" start again +{start_again}" if start_again else "",
                    f" reset of {reset_len}" if reset_len != 2 else ""])
    head = f"{name:<20} {variant:<6} n {NSEQ:>3} dm {DM:>3} d {D:>2} {R}x{C}{feed}:"

    def finish(wrong, text, **more):
        res.update(wrong=wrong, line=f"{head} {text}", **more)
        if not quiet:
            print(res["line"], flush=True)
        return res

    d.mkdir(parents=True, exist_ok=True)
    (d / "o.out").write_text("")
    hybrid = variant == "hybrid"
    files = [str(f) for f in (HYBRID_SRC if hybrid else (src or DSP_SRC))]
    defs = ["-DSIM", "-DHEAD_HYBRID"] if hybrid else ["-DHEAD_DSP"]
    params = [f"-Ptb_attention.{k}={p[k]}" for k in PARAMS]
    with open(d / "iverilog.log", "w") as fh:
        comp = subprocess.run(["iverilog", "-g2012", "-s", "tb_attention", *defs, "-o", str(d / "tb.vvp"), *params,
                               str(HERE / "tb_attention.v"), str(HERE / "int_sop_4.v"), *files],
                              stdout=fh, stderr=subprocess.STDOUT)
    errs = [ln for ln in (d / "iverilog.log").read_text().splitlines() if "error" in ln.lower()]
    refused = comp.returncode != 0 and any(GUARD in ln for ln in errs) \
        and all(GUARD in ln or "error(s) during elaboration" in ln for ln in errs)      # a guard, and nothing else
    if expect == "domain":
        return finish(0 if refused else 1, "outside the head's domain: " + ("elaboration refused by the guard, as it must be"
                      if refused else "NOT REFUSED (no guard stopped the elaboration)"), cycles=None, refused=refused)
    if comp.returncode != 0:
        return finish(1, f"FAIL: iverilog exit {comp.returncode}" + (" (a domain guard)" if refused else "")
                      + f", {d / 'iverilog.log'}", cycles=None, refused=refused)
    # the reference of the run the log ends with, and the stimulus files
    g = head_ref.geometry(NSEQ, D, BKV, R, C)
    RB, NXW, NRW = g["RB"], NSEQ * 8, NSEQ * g["NTQ"]
    write_inputs(d, variant, p, X, W3, X2=second if reset_after else None)
    want = reference(variant, p, second if reset_after else X, *W3)["words"]
    plus = [f"+dir={d}", f"+start_at={start_at}", f"+rows_at={rows_at}", f"+xgaps={xgaps}",
            f"+pause_at={pause_at}", f"+pause={pause}", f"+xhold={xhold}", f"+start_again={start_again}",
            f"+reset_after={reset_after}", f"+reset_len={reset_len}"]
    with open(d / "iverilog.log", "a") as fh:
        sim = subprocess.run(["vvp", "-n", str(d / "tb.vvp"), *plus], stdout=fh, stderr=subprocess.STDOUT)
    # the event log: the run after the last reset release, and what happened before it
    EV = ("r", "s", "b", "t", "x", "p", "g", "f", "l", "m", "w", "d", "k")
    META = ("under", "over", "max", "slack", "rows", "lost", "tok", "err", "drops", "param", "stall")
    lines = [ln.split() for ln in (d / "o.out").read_text().splitlines() if ln.strip()]
    stalled = [int(ln[1]) for ln in lines if ln[0] == "stall"]
    if sim.returncode != 0 and not (expect == "starved" and stalled):
        return finish(1, f"FAIL: vvp exit {sim.returncode}" + (f" (the testbench's watchdog at cycle {stalled[0]})"
                      if stalled else "") + f", {d / 'iverilog.log'}", cycles=None)
    ev_all = [ln for ln in lines if ln[0] in EV]
    meta = {ln[0]: [int(x) for x in ln[1:]] for ln in lines if ln[0] in META}
    rel = [i for i, ln in enumerate(ev_all) if ln[0] == "r"]
    if not rel:
        return finish(1, f"FAIL: no reset release in the event log, {d / 'o.out'}", cycles=None)
    cut = rel[-2] + 1 if len(rel) > 1 else 0             # the run the last reset cut short: after the release before it
    pre, ev = ev_all[cut:rel[-1]], ev_all[rel[-1] + 1:]
    cyc = lambda evs, k: [int(e[1]) for e in evs if e[0] == k]              # noqa: E731
    got_w = [(int(e[1]), hexint(e[2])) for e in ev if e[0] == "w"]
    s_cyc, m_cyc, d_cyc = cyc(ev, "s"), cyc(ev, "m"), cyc(ev, "d")
    b_ev = [(int(e[1]), e[2]) for e in ev if e[0] == "b"]
    once = {k: cyc(ev, k) for k in ("t", "x", "p", "g", "f", "l")}
    # every word, in emission order
    got = [w for _, w in got_w]
    bad = sum(a != b for a, b in zip(got, want)) + abs(len(got) - len(want))
    # the protocol: one start (two with start_again), a softmax start per run, done once and DONE_LAT cycles after the
    # last word, busy from the cycle after the first start through the cycle of done; the token rows and the core's rows
    # counted; the DSP head's projections start once, the cycle after the last token word, and their GEMMs end before
    # the first row word; nothing lost, nothing taken past the pass
    s0 = s_cyc[0] if s_cyc else None
    checks = dict(
        words=bool(got_w), starts=len(s_cyc) == (2 if start_again else 1), softmax_starts=len(m_cyc) == RB,
        done=len(d_cyc) == 1 and bool(got_w) and d_cyc[0] == got_w[-1][0] + DONE_LAT,
        busy=bool(s_cyc) and bool(d_cyc) and b_ev == [(s0 + 1, "1"), (d_cyc[0] + 1, "0")],
        tokens=meta.get("tok") == [NXW, 0] and all(len(once[k]) == 1 for k in ("t", "x")),
        rows=meta.get("rows") == [NRW] * 3 and meta.get("lost") == [0] and all(len(once[k]) == 1 for k in ("f", "l")),
    )
    if hybrid:
        checks.update(drops=meta.get("drops") == [0])
    else:
        checks.update(projections=all(len(once[k]) == 1 for k in ("x", "p", "g", "f")) and once["p"][0] == once["x"][0] + 1
                      and once["g"][0] < once["f"][0])
    failed = [k for k, ok in checks.items() if not ok]
    # the monitors and the crossbars' flags
    under, over, err = meta.get("under", [-1] * 3), meta.get("over", [-1] * 3), meta.get("err", [-1])[0]
    monitors = sum(abs(x) for x in under + over) + abs(err)
    # where the reset landed, from the events of the run it cut short
    n_pre = {k: len(cyc(pre, k)) for k in EV}
    k_line = [e for e in pre if e[0] == "k"]
    at = dict(zip(("tokens", "y", "rows"), (int(x) for x in k_line[-1][2:5]))) if k_line else {}
    units = dict(PR=g["Q"] * 8 // D if hybrid else 1, NTQ=g["NTQ"])
    landed = (not reset_after) or (bool(at) and LANDINGS[landing](n_pre, at, units))
    if expect == "starved":                  # the pace broken on purpose: the softmax must have been starved and counted
        wrong = 0 if under[0] > 0 or under[2] > 0 else 1
    else:
        wrong = bad + len(failed) + monitors + (0 if landed else 1)
    rel0 = lambda v: v[0] - s0 if v and s_cyc else None                    # noqa: E731
    fmax = dict(zip(("sf", "pf", "of"), meta.get("max", [None] * 3)))
    slack = dict(zip(("sf", "of"), meta.get("slack", [None] * 2)))
    res.update(words=len(got), bad=bad, cycles=rel0(d_cyc), softmax_starts=[m - s0 for m in m_cyc] if s_cyc else [],
               first_token=rel0(once["t"]), last_token=rel0(once["x"]), proj_start=rel0(once["p"]),
               gemm_done=rel0(once["g"]), first_row=rel0(once["f"]), last_row=rel0(once["l"]),
               first_word=got_w[0][0] - s0 if got_w and s_cyc else None, fifo_max=fmax, slack=slack, under=under,
               over=over, crossbar_err=err, drops=meta.get("drops", [None])[0], protocol_failed=failed,
               events_ok=not failed, landed=landed, pre_reset=dict(n_pre, **at) if reset_after else None,
               LEAD=meta.get("param", [None] * 4)[3], stalled=bool(stalled))
    if expect == "starved":
        return finish(wrong, f"the token pace broken on purpose ({len(got)} words, not compared"
                      + (", the run ended in the stall watchdog" if stalled else "") + f"): the monitors counted "
                      f"{under[0]} score reads and {under[2]} o_part reads on an empty FIFO"
                      + (", as they must" if not wrong else ": NOT COUNTED"))
    note = ""
    if reset_after:
        note = (f", reset {'in ' + str(landing) + ' ok' if landed else 'MISSED ' + str(landing)} (before it: "
                f"{at.get('tokens')} token words, {at.get('y')} projection words, {at.get('rows')} row words, "
                f"{n_pre['m']} softmax starts, {n_pre['w']} O words)")
    flags = (f", PROTOCOL {failed}" if failed else "") + ("" if not monitors else
                                                          f", FIFO under {under} over {over} crossbar err {err}")
    proj = f", gemm {res['proj_start']}..{res['gemm_done']}" if not hybrid else ""
    return finish(wrong, f"{len(got)} words, {wrong} wrong, {res['cycles']} cycles, softmax at "
                  f"{' '.join(str(x) for x in res['softmax_starts'])}, tokens in {res['last_token']}{proj}, rows "
                  f"{res['first_row']}..{res['last_row']}, fifo max {fmax['sf']}/{fmax['pf']}/{fmax['of']} slack "
                  f"{slack['sf']}/{slack['of']}{flags}{note}")


# ---- the operands ------------------------------------------------------------------------------------------------------
def rnd(r, c, rng):
    return [[rng.randint(-128, 127) for _ in range(c)] for _ in range(r)]


def const(r, c, v):
    return [[v] * c for _ in range(r)]


def pick(r, c, rng, values=(-128, 127)):
    return [[rng.choice(values) for _ in range(c)] for _ in range(r)]


def select(DM, D, first=0, flip=False):
    """W with a single 1 per column: column n takes row first + n of W (first + D - 1 - n when flip), so X W is D
    consecutive values of every token row, X[:, first : first + D], in order or reversed. The hybrid's projection (the
    low byte of X W) then passes those token values through unchanged, and the core's extremes can be set from X."""
    return [[1 if k == first + (D - 1 - n if flip else n) else 0 for n in range(D)] for k in range(DM)]


def params(NSEQ, DM, D, BKV=16, R=128, C=64, OW=21, FS=7, CH=4):
    return dict(NSEQ=NSEQ, DM=DM, D=D, BKV=BKV, R=R, C=C, OW=OW, FS=FS, CH=CH)


def random_case(name, variant, p, rng, **kw):
    n, dm, d = p["NSEQ"], p["DM"], p["D"]
    X, W3 = rnd(n, dm, rng), tuple(rnd(dm, d, rng) for _ in range(3))
    if kw.get("reset_after"):
        kw["second"] = rnd(n, dm, rng)
    return case(name, variant, p, X, W3, **kw)


def shape_case(variant, NSEQ, DM, D, BKV, R, C, OW, FS, CH, seed=11, out=None, src=None, **_):
    """One random int8 case at a shape, the parameters as mapping.py gives them (extra keys ignored): cycles (start ->
    done, the weights preloaded, the token rows streamed from the cycle after start), wrong (0 = pass), words,
    softmax_starts, last_row (the last row word into the core), fifo_max, and the rest of case()'s result."""
    p = params(NSEQ, DM, D, BKV, R, C, OW, FS, CH)
    return random_case(f"n{NSEQ}dm{DM}d{D}", variant, p, random.Random(seed), out=out,
                       src=src if variant == "dsp" else None)


# ---- the regression set ------------------------------------------------------------------------------------------------
def fixed_cases(variant):
    """The fixed cases of one variant as (function, args, kwargs) triples; each call returns a result dict. The cycles
    in the comments are measured, after start, at the default stimulus."""
    bt, jf, jc, v2 = params(128, 128, 64), params(32, 64, 32), params(128, 128, 16), params(128, 192, 64)
    sm = params(128, 64, 16)                  # JetClass's core behind d_model 64: two runs of 8 blocks, a quick DSP head
    R = random.Random
    n, dm, d = bt["NSEQ"], bt["DM"], bt["D"]
    v = variant
    cases = [
        # BERT-Tiny, two seeds (the development shape: 2 runs of 8 key blocks)
        (random_case, ("bert_tiny_a", v, bt, R(11)), {}),
        (random_case, ("bert_tiny_b", v, bt, R(13)), {}),
        # d_model 192: the hybrid's projections on V = 2 row tiles with the padded lane (elements 192 .. 255 of the
        # window are zero); the DSP head's projections on 48 DSPs per lane in 12 chains
        (random_case, ("dm192_v2", v, v2, R(23)), {}),
        # extremes: X and W all 127, all -128, and both drawn from the two rails
        (case, ("ext_pos", v, bt, const(n, dm, 127), (const(dm, d, 127),) * 3), {}),
        (case, ("ext_neg", v, bt, const(n, dm, -128), (const(dm, d, -128),) * 3), {}),
        (case, ("ext_rails", v, bt, pick(n, dm, R(29)), tuple(pick(dm, d, R(s)) for s in (31, 37, 41))), {}),
    ]
    if v == "hybrid":
        # BERT-Tiny: tokens in at 1,278, softmax runs from 741 and 2,225, done at 3,709. JetFormer-150P: 318, 372, 736.
        # JetClass: 1,278, 694 and 2,178, 3,662. (The Hybrid head of 2026-11-16: a token row is a burst of 8 plane words,
        # one row in 10 cycles; a reset or a pause between two bursts is not inside a token row.)
        cases += [
            # the core's extremes through the projection: W passes token values through (select), so X all 127 gives
            # Q = K = V = 127 and X all -128 gives -128 (every score saturates at 127); and X drawn from the two rails
            # with Q, K, V taking different values of it (Q the first D, K the next D, V the first D reversed): scores at
            # both rails, P at EXP(0) and EXP(-128), the largest o_part sums
            (case, ("ext_sel_pos", v, bt, const(n, dm, 127), (select(dm, d),) * 3), {}),
            (case, ("ext_sel_neg", v, bt, const(n, dm, -128), (select(dm, d),) * 3), {}),
            (case, ("ext_sel_rails", v, bt, pick(n, dm, R(139)),
                    (select(dm, d), select(dm, d, first=d), select(dm, d, flip=True))), {}),
            # a reset in the first softmax run (tokens still streaming) and in the second, each followed by a clean run
            # on new tokens; the crossbars are preloaded again at the release
            (random_case, ("reset_run0", v, bt, R(43)), dict(reset_after=1000, landing="run0")),
            (random_case, ("reset_run1", v, bt, R(47)), dict(reset_after=2900, landing="run1")),
            # a reset inside a token row, and inside a packed core word (PR = 2 and PR = 4), and with the V = 2 tree full
            (random_case, ("reset_tokens", v, bt, R(53)), dict(reset_after=433, landing="tokens")),
            (random_case, ("reset_pack2", v, jf, R(59)), dict(reset_after=173, landing="pack")),
            (random_case, ("reset_pack4", v, jc, R(61)), dict(reset_after=407, landing="pack")),
            (random_case, ("reset_v2", v, v2, R(67)), dict(reset_after=305, landing="tokens")),
            # a reset of a single cycle, inside a packed word and in the run
            (random_case, ("reset_1cycle", v, jf, R(131)), dict(reset_after=175, reset_len=1, landing="pack")),
            (random_case, ("reset_1cycle_run", v, jf, R(137)), dict(reset_after=600, reset_len=1, landing="run0")),
            # idle cycles between the token words (the projections' x_rdy and the producer's gaps interleave)
            (random_case, ("xgaps", v, bt, R(71)), dict(xgaps=1)),
            (random_case, ("xgaps_jf", v, jf, R(73)), dict(xgaps=1)),
            (random_case, ("xgaps_jc", v, jc, R(79)), dict(xgaps=1)),
            # the token pace (the core's rule: its softmax cannot wait once the first S rows are in). A pause before the
            # S-th row (before the burst of row 63) only delays the head; after it the stream may pause 322 cycles at
            # BERT-Tiny and no more (measured 2026-11-16: score slack 0 at 322, one starved read at 323). A row waits 2
            # idle cycles between bursts in any case, so this pause delays row 64 by 320 cycles: the limit of
            # scripts/dsp_cycles.py. 400 starve the softmax, which the monitors must count (the head itself gives no
            # sign: done comes on time, O is wrong); JetFormer-150P has one run: any pace
            (random_case, ("pause_before_s", v, bt, R(83)), dict(pause_at=504, pause=1500)),
            (random_case, ("pause_edge", v, bt, R(89)), dict(pause_at=512, pause=322)),
            (random_case, ("pace_starved", v, bt, R(89)), dict(pause_at=512, pause=400, expect="starved")),
            (random_case, ("pause_jf", v, jf, R(113)), dict(pause_at=203, pause=2000)),
            # start against the tokens: after every row went through, in the middle of them, long before the first
            (random_case, ("start_last", v, bt, R(97)), dict(start_at=1500)),
            (random_case, ("start_mid", v, jc, R(101)), dict(start_at=300)),
            (random_case, ("tokens_late", v, jf, R(103)), dict(rows_at=700)),
            # a second start pulse, in the first run and after done: ignored (one start per reset)
            (random_case, ("start_again", v, bt, R(107)), dict(start_again=1000)),
            (random_case, ("start_after_done", v, jf, R(127)), dict(start_again=790)),
            # DeiT-T (n 256: 4 runs of 16 key blocks, d_model 192 on V = 2 row tiles): the core gives its PV DIMM the
            # half-row copy (dsp_dimm's CPW 2), without which the PV DIMM would fall behind the softmax's slots
            (random_case, ("deit_t", v, params(256, 192, 64), R(109)), {}),
        ]
    else:
        # BERT-Tiny: tokens in at 1,024, GEMMs 1,025 - 2,137, rows 2,139 - 3,162, softmax runs from 2,732 and 4,216,
        # done at 5,700. The small shape: GEMMs 1,025 - 1,308, rows 1,310 - 1,565, runs from 1,471 and 2,955, done at 4,439.
        cases += [
            # X all 127 on W all -128: Q = K = V = -128 (ext_pos and ext_neg both give 127)
            (case, ("ext_pos_neg", v, bt, const(n, dm, 127), (const(dm, d, -128),) * 3), {}),
            # start only after the tokens are all loaded (the GEMMs running), and idle cycles inside the token load
            (random_case, ("start_after_tokens", v, bt, R(43)), dict(start_at=1064)),
            (random_case, ("gaps", v, bt, R(47)), dict(xgaps=1)),
            # a reset inside a token row of the load, and one in the first softmax run (rows still going into the core),
            # each followed by a clean run on new tokens: the weights are not loaded again (the BRAMs keep them)
            (random_case, ("reset_tokens", v, bt, R(53)), dict(reset_after=517, landing="tokens")),
            (random_case, ("reset_run0", v, bt, R(57)), dict(reset_after=3000, landing="run0")),
        ]
    cases += [
        # JetFormer-150P (S 32, one run of 2 blocks; the hybrid's packer at PR = 2) and JetFormer-JetClass (D 16: TO 8,
        # rows of 2 core words; the packer at PR = 4)
        (random_case, ("jetformer_150p", v, jf, R(17)), {}),
        (random_case, ("jetclass", v, jc, R(19)), {}),
    ]
    if v == "dsp":
        cases += [
            # resets on the small shape, each followed by a clean run on new tokens with the weights not loaded again:
            # inside a token row, in the GEMMs, inside a row going into the core, in the first softmax run and in the
            # second; and one in JetFormer-150P's single run
            (random_case, ("reset_tokens_sm", v, sm, R(59)), dict(reset_after=517, landing="tokens")),
            (random_case, ("reset_gemm_sm", v, sm, R(61)), dict(reset_after=1150, landing="gemm")),
            (random_case, ("reset_rows_sm", v, sm, R(67)), dict(reset_after=1401, landing="rows")),
            (random_case, ("reset_run0_sm", v, sm, R(71)), dict(reset_after=2300, landing="run0")),
            (random_case, ("reset_run1_sm", v, sm, R(73)), dict(reset_after=3600, landing="run1")),
            (random_case, ("reset_run_jf", v, jf, R(79)), dict(reset_after=700, landing="run0")),
            # a reset of a single cycle, inside a row going into the core and in the first run
            (random_case, ("reset_1cycle", v, sm, R(137)), dict(reset_after=1403, reset_len=1, landing="rows")),
            (random_case, ("reset_1cycle_run", v, sm, R(139)), dict(reset_after=2300, reset_len=1, landing="run0")),
            # start against the load: with the last token word, after every row is in the core, long before the tokens
            (random_case, ("start_last_token", v, sm, R(89)), dict(start_at=1024)),
            (random_case, ("start_after_rows", v, sm, R(97)), dict(start_at=1700)),
            (random_case, ("tokens_late", v, sm, R(101)), dict(rows_at=500)),
            # idle cycles in the token load and a long pause inside a token row (the DSP head buffers the tokens: any
            # pace)
            (random_case, ("gaps_sm", v, sm, R(103)), dict(xgaps=1)),
            (random_case, ("gaps_jf", v, jf, R(107)), dict(xgaps=1)),
            (random_case, ("pause", v, sm, R(109)), dict(pause_at=517, pause=700)),
            # x_v held high on a poison word after the pass: x_rdy must stay low (one pass per reset)
            (random_case, ("xhold", v, sm, R(113)), dict(xhold=1)),
            # a second start pulse, in the first run and after done: ignored (one start per reset)
            (random_case, ("start_again", v, sm, R(127)), dict(start_again=2000)),
            (random_case, ("start_after_done", v, sm, R(131)), dict(start_again=4450)),
        ]
    return cases


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", choices=VARIANTS)
    for k in PARAMS:
        ap.add_argument(f"--{k}", type=int)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out")
    ap.add_argument("--jobs", type=int, default=8, help="cases simulated at once")
    ap.add_argument("--only", help="comma-separated names of fixed cases")
    ap.add_argument("--skip", help="comma-separated names of fixed cases to leave out")
    ap.add_argument("--json", help="also write the fixed cases' result dicts to this file")
    ap.add_argument("--list", action="store_true", help="print the fixed cases' names and stop")
    a = ap.parse_args(argv)
    if any(getattr(a, k) is not None for k in ("NSEQ", "DM", "D")):
        if None in (a.NSEQ, a.DM, a.D) or a.variant is None:
            ap.error("a shape needs --variant, --NSEQ, --DM and --D")
        given = {k: getattr(a, k) for k in PARAMS if getattr(a, k) is not None}
        p = {**dict(BKV=16, R=128, C=64, OW=21, FS=7, CH=4), **given}
        r = shape_case(a.variant, **p, seed=a.seed, out=a.out)
        print("PASS" if not r["wrong"] else f"FAIL: {r['wrong']}")
        return 1 if r["wrong"] else 0
    todo = [c for v in ((a.variant,) if a.variant else VARIANTS) for c in fixed_cases(v)]
    if a.only:
        names = set(a.only.split(","))
        todo = [c for c in todo if c[1][0] in names]
    if a.skip:
        names = set(a.skip.split(","))
        todo = [c for c in todo if c[1][0] not in names]
    if a.list:
        print("\n".join(f"{c[1][1]:<6} {c[1][0]}" for c in todo))
        return 0
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
        futs = [pool.submit(fn, *args, **dict(kw, quiet=True)) for fn, args, kw in todo]
        results = []
        for fu in futs:                       # in case order, each line as soon as its case and those before it are done
            results.append(fu.result())
            print(results[-1]["line"], flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=1) + "\n")
    tag = lambda r: f"{r['name']}_{r['variant']}"                           # noqa: E731
    failed = [tag(r) for r in results if r["wrong"]]
    why = dict(domain="a shape the guard refuses", starved="the softmax starved on purpose and counted")
    special = [f"{tag(r)} ({why[r['expect']]})" for r in results if r["expect"] and not r["wrong"]]
    note = f"; {len(special)} of them as they must be: {', '.join(special)}" if special else ""
    print(f"ALL PASS ({len(results)} cases{note})" if not failed else
          f"FAIL: {len(failed)} of {len(results)} cases: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
