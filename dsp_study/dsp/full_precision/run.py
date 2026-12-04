#!/usr/bin/env python3
"""run.py: the driver of the full-precision DSP-only head (PLAN.md of this folder, exp.md D40). It launches the
simulations and the VTR runs of dsp/full_precision/, with the steps of scripts/run.py.
  run.py ref <module>            the inputs and the expected outputs of the smallest case of a module, for a manual
                                 check: proj, dimm, softmax, core, head. It starts no simulation
  run.py sim modes               iverilog on fp_smoke (the two DSP modes that are new in the study) against plain
                                 integer arithmetic: each word of s and m
  run.py sim proj                iverilog on dsp_proj in its three forms (Q and K, V, the output projection): each
                                 value of Y against ref.py, the events and the cycles
  run.py sim dimm                iverilog on dsp_dimm in its three forms (QK^T of each head, PV): each value of each
                                 job against ref.py, the jobs, the dones and the period of the jobs
  run.py sim softmax             iverilog on dsp_softmax with the scores of each head: each word of P and of O against
                                 ref.py (the integer model of precision_bounds.py), and O against a float64 softmax
  run.py sim nl                  iverilog on nl_clb, the exp unit alone: each input value u against precision_bounds.py
  run.py sim core [--jobs 8]     iverilog on attn_core with the widths of each head: each word of O against ref.py, the
                                 FIFO monitors, the events, and O against a float64 attention
  run.py sim head [--small]      iverilog on dsp_attention_o, the head with the output projection, at d_model 128 and
                                 n = 128: each word of Y against ref.py. --small: 32 tokens, d_model 64, d 32
  run.py vtr smoke [--dry]       one VTR flow run of fp_smoke on the arch of the DSP-only head: the flow maps one chain
                                 of two int_sop_2 and one mult_add_int_27x27 to 3 DSPs. --dry prints the top, the arch
                                 file and the folder, and starts no flow
  run.py vtr <d_model> [--dry]   one build of dsp_attention_o at n = 2048: the synthesis, then VPR for the seeds 11, 13
                                 and 17 (scripts/build.py: the cache, the memory gate, the gates on the DSP count).
                                 --dry prints the top, the expected counts and the folders, and starts no flow
  run.py table                   the builds that have records: tiles, Fmax, cycles and ADP against the same points of
                                 the page (results/attention_o_n2048.csv)
A VTR run starts only on the user's go. Run files: dsp_study/work/full_precision/ (git does not track work/): dsp/ for
the simulations and the smoke, vtr_run/ for the builds.
The steps use the functions of dsp_study/scripts/ (the generator, the arch file, the flow, the gates); they do not
copy them."""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent             # dsp_study/dsp/full_precision/
STUDY = HERE.parents[1]                            # dsp_study/
TB = HERE / "tb"                                   # the testbenches and the simulation models of the DSP modes
WORK = STUDY / "work" / "full_precision" / "dsp"
sys.dont_write_bytecode = True
for _p in (STUDY / "scripts", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import ref  # noqa: E402

DSP_MODELS = [TB / "int_sop_4.v", TB / "int_sop_2.v", TB / "mult_add_int_27x27.v"]   # the simulation models

SMOKE_TOP, SMOKE_DSPS, SMOKE_SEED = "fp_smoke", 3, 11
SMOKE_V = """// fp_smoke: the two DSP modes that the full-precision RTL adds to the study. One chain of two int_sop_2 (the 18x19
// mode): s = a0 b0 + a1 b1 + a2 b2 + a3 b3. One mult_add_int_27x27 (the 27x27 mode): m = x y + z. Each operand is
// signed. Each input and output is a register. The operands of the second DSP of the chain are one cycle late, as in
// the kernels. dsp/full_precision/run.py writes this file. Do not edit it.
module fp_smoke (
    input  wire        clk,
    input  wire        reset,
    input  wire [17:0] a0, a1, a2, a3,
    input  wire [18:0] b0, b1, b2, b3,
    input  wire [26:0] x, y,
    input  wire [35:0] z,
    output reg  [36:0] s,
    output reg  [63:0] m
);
    reg [17:0] a0q, a1q, a2q, a3q, a2r, a3r;
    reg [18:0] b0q, b1q, b2q, b3q, b2r, b3r;
    reg [26:0] xq, yq;
    reg [35:0] zq;
    wire [36:0] link, r0, r1;
    wire [63:0] rm;
    always @(posedge clk) begin
        a0q <= a0; a1q <= a1; a2q <= a2; a3q <= a3; a2r <= a2q; a3r <= a3q;
        b0q <= b0; b1q <= b1; b2q <= b2; b3q <= b3; b2r <= b2q; b3r <= b3q;
        xq <= x; yq <= y; zq <= z;
        s <= r1;
        m <= rm;
    end
    int_sop_2 u0 (.clk(clk), .reset(reset), .mode_sigs(12'd0), .ax(a0q), .ay(b0q), .bx(a1q), .by(b1q),
        .result(r0), .chainout(link));
    int_sop_2 u1 (.clk(clk), .reset(reset), .mode_sigs(12'd0), .ax(a2r), .ay(b2r), .bx(a3r), .by(b3r),
        .chainin(link), .result(r1), .chainout());
    mult_add_int_27x27 um (.clk(clk), .reset(reset), .mode_sigs(12'd0), .ax(xq), .ay(yq), .bx(zq),
        .result(rm), .chainout(), .scanout());
endmodule
"""
FIELDS = (("a0", 18), ("a1", 18), ("a2", 18), ("a3", 18), ("b0", 19), ("b1", 19), ("b2", 19), ("b3", 19),
          ("x", 27), ("y", 27), ("z", 36))         # the ports of fp_smoke from bit 0 of a test vector, each signed


def iverilog(top: str, files: list, out: Path, params: dict | None = None, plus: dict | None = None) -> None:
    """Compiles `files` with the top `top` and runs it with +dir=out and the plusargs `plus`. The log is
    out/iverilog.log. A failure of iverilog or of the simulation stops the driver with the path of the log."""
    out.mkdir(parents=True, exist_ok=True)
    log = out / "iverilog.log"
    cmd = ["iverilog", "-g2012", "-s", top, "-o", str(out / "tb.vvp"), *[f"-P{top}.{k}={v}" for k, v in (params or {}).items()],
           *[str(f) for f in files]]
    args = [f"+dir={out}", *[f"+{k}={v}" for k, v in (plus or {}).items()]]
    with open(log, "w") as fh:
        for c in (cmd, ["vvp", "-n", str(out / "tb.vvp"), *args]):
            if subprocess.run(c, stdout=fh, stderr=subprocess.STDOUT).returncode:
                raise SystemExit(f"run.py: {c[0]} failed, see {log}")


def smoke_vectors(n: int, seed: int = 13) -> list:
    """n test vectors of fp_smoke, each a dict of signed port values: first each port at its two ends, then random."""
    if n < 4:
        raise ValueError(f"{n} vectors: the 4 edge vectors come first")
    lo = {k: -(1 << (w - 1)) for k, w in FIELDS}
    hi = {k: (1 << (w - 1)) - 1 for k, w in FIELDS}
    rng = random.Random(seed)
    mix = {k: (lo[k] if i % 2 else hi[k]) for i, (k, _) in enumerate(FIELDS)}
    return [lo, hi, mix, {k: 0 for k, _ in FIELDS}] + [{k: rng.randint(lo[k], hi[k]) for k, _ in FIELDS} for _ in range(n - 4)]


def smoke_expected(v: dict) -> tuple:
    """(s, m) of fp_smoke for one vector, as the unsigned words of the ports: 37 and 64 bits."""
    s = sum(v[f"a{i}"] * v[f"b{i}"] for i in range(4))
    return s & ((1 << 37) - 1), (v["x"] * v["y"] + v["z"]) & ((1 << 64) - 1)


def sim_modes(out: Path | None = None, n: int = 64) -> dict:
    """fp_smoke in iverilog with the simulation models of the two DSP modes; each word against smoke_expected."""
    out = Path(out) if out else WORK / "sim" / "modes"
    out.mkdir(parents=True, exist_ok=True)
    vec = smoke_vectors(n)
    words = []
    for v in vec:
        word, at = 0, 0
        for k, w in FIELDS:
            word |= (v[k] & ((1 << w) - 1)) << at
            at += w
        words.append(f"{word:x}")
    (out / "in.hex").write_text("\n".join(words) + "\n")
    (out / "fp_smoke.v").write_text(SMOKE_V)
    iverilog("tb_fp_smoke", [TB / "tb_fp_smoke.v", out / "fp_smoke.v", *DSP_MODELS], out, dict(NV=n))
    got = [tuple(int(x, 16) for x in ln.split()) for ln in (out / "out.txt").read_text().splitlines() if ln.strip()]
    want = [smoke_expected(v) for v in vec]
    wrong = sum(g != w for g, w in zip(got, want)) + abs(len(got) - len(want))
    print(f"modes: fp_smoke, {len(got)} words of s and m, {wrong} wrong ({out})", flush=True)
    return dict(words=len(got), wrong=wrong, out=str(out))


def vtr_smoke(dry: bool, root: Path | None = None) -> int:
    """One flow run of fp_smoke (elaboration, Parmys, ABC, VPR, seed 11) and the gates of scripts/vtr.py."""
    import arch
    import vtr
    work = Path(root) if root else WORK / "vtr_smoke"
    work.mkdir(parents=True, exist_ok=True)
    src = work / "fp_smoke.v"
    src.write_text(SMOKE_V)
    a = Path(arch.original()).resolve()
    expected = dict(dpe=0, dsp=SMOKE_DSPS)
    print(f"vtr smoke: top {SMOKE_TOP}, {src}\n  arch {a}\n  folder {work}, seed {SMOKE_SEED}, expected {expected}: "
          f"1 flow run", flush=True)
    if dry:
        print("  --dry: no flow started")
        return 0
    rec = vtr.build(src, SMOKE_TOP, a, work, SMOKE_SEED, expected)
    (work / "vtr.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    f = rec.get("flow") or {}
    print(f"vtr smoke: ok {rec['ok']}, checks {rec.get('checks')}, Fmax {f.get('fmax_mhz')} MHz, resources "
          f"{f.get('resources')}, gates {rec.get('gates')}, {rec.get('wall_s')} s\n  record {work / 'vtr.json'}"
          + (f"\n  error: {rec['error']}" if rec.get("error") else ""), flush=True)
    return 0 if rec["ok"] else 1


# ---- the words of the testbenches ---------------------------------------------------------------------------------------
def pack(vals: list, bits: int) -> int:
    """One word: value i at bits i * bits, each a signed value of `bits` bits."""
    lo, hi = -(1 << (bits - 1)), (1 << bits) - 1                      # a signed value, or its unsigned word
    if any(not lo <= v <= hi for v in vals):
        raise ValueError(f"a value outside {bits} bits")
    return sum((v & ((1 << bits) - 1)) << (i * bits) for i, v in enumerate(vals))


def unpack(word: int, n: int, bits: int) -> list:
    """The n signed values of one word."""
    out = [(word >> (i * bits)) & ((1 << bits) - 1) for i in range(n)]
    return [v - (1 << bits) if v >> (bits - 1) else v for v in out]


def hexword(text: str) -> int | None:
    """The word of one hex field of a log; None for a word with x or z."""
    try:
        return int(text, 16)
    except ValueError:
        return None


def load_words(vals: list, bits: int) -> list:
    """One row or column of K values as the 8 load words of K/8 values each, the first values in the first word."""
    n = len(vals) // 8
    if n < 1 or len(vals) % 8:
        raise ValueError(f"{len(vals)} values: a row is 8 load words")
    return [pack(vals[w * n:(w + 1) * n], bits) for w in range(8)]


def hexfile(path: Path, words: list, bits: int) -> None:
    path.write_text("".join(f"{w:0{(bits + 3) // 4}x}\n" for w in words))


# ---- proj.v -------------------------------------------------------------------------------------------------------------
PROJ_PARAMS = ("NTOK", "DM", "D", "TN", "CH", "SHIFT", "Q", "AB", "CB")
PROJ_SRC = [HERE / "proj.v"]


def proj_params(form: str, NTOK: int, DM: int, D: int, TN: int, CH: int = 4, Q: int | None = None, SHIFT: int | None = None) -> dict:
    """The parameters of dsp_proj for one form of ref.proj_form at a shape."""
    f = ref.proj_form(form, DM)
    return dict(NTOK=NTOK, DM=DM, D=D, TN=TN, CH=CH, SHIFT=f["SHIFT"] if SHIFT is None else SHIFT, Q=TN if Q is None else Q,
                AB=f["AB"], CB=f["CB"])


def proj_case(name: str, p: dict, X: list, W: list, gaps: int = 0, reset_after: int = 0, X2=None, W2=None,
              out: Path | None = None) -> dict:
    """dsp_proj in iverilog: each value of Y in row order against ref.proj, and the events (one start, the done of the
    engine before the first word, done one cycle after the last word). reset_after > 0: a reset that many cycles after
    start, then the run again on X2 and W2; the words must be those of X2 and W2 only."""
    d = Path(out) if out else WORK / "sim" / "proj" / name
    d.mkdir(parents=True, exist_ok=True)
    DM, D, TN, AB, CB = p["DM"], p["D"], p["TN"], p["AB"], p["CB"]

    def files(tag, Xs, Ws):
        hexfile(d / f"x{tag}.hex", [w for row in Xs for w in load_words(row, AB)], DM * AB // 8)
        hexfile(d / f"w{tag}.hex", [w for j in range(D) for w in load_words([Ws[k][j] for k in range(DM)], 8)], DM)

    files("", X, W)
    if reset_after:
        files("2", X2, W2)
    iverilog("tb_dsp_proj", [TB / "tb_dsp_proj.v", *DSP_MODELS, *PROJ_SRC], d, {k: p[k] for k in PROJ_PARAMS},
             dict(gaps=gaps, reset_after=reset_after))
    lines = [ln.split() for ln in (d / "y.out").read_text().splitlines() if ln.strip()]
    last = max(i for i, ln in enumerate(lines) if ln[0] == "r")
    ev = lines[last + 1:]
    cyc = {k: [int(e[1]) for e in ev if e[0] == k] for k in "sgwd"}
    words = [hexword(e[2]) for e in ev if e[0] == "w"]
    got = [None if w is None else unpack(w, TN, CB) for w in words]
    Y = ref.proj(X2 if reset_after else X, W2 if reset_after else W, p["SHIFT"], CB)
    want = [row[t * TN:(t + 1) * TN] for row in Y for t in range(D // TN)]
    wrong = sum(g != w for g, w in zip(got, want)) + abs(len(got) - len(want))
    events = bool(words) and len(cyc["s"]) == len(cyc["g"]) == len(cyc["d"]) == 1 and cyc["g"][0] < cyc["w"][0] \
        and cyc["d"][0] == cyc["w"][-1] + 1
    wrong += 0 if events else 1
    flat = [v for row in Y for v in row]
    sat_n = sum(v in (-(1 << (CB - 1)), (1 << (CB - 1)) - 1) for v in flat)
    total = cyc["d"][0] - cyc["s"][0] if cyc["s"] and cyc["d"] else None
    print(f"proj {name:<16} n {p['NTOK']:>3} dm {DM:>3} d {D:>3} TN {TN:>2} CH {p['CH']} AB {AB:>2} CB {CB:>2} SHIFT {p['SHIFT']:>2}: "
          f"{len(got):>4} words, {wrong} wrong, {sat_n} of {len(flat)} values at the limit, {total} cycles", flush=True)
    return dict(name=name, words=len(got), wrong=wrong, saturated=sat_n, values=len(flat), cycles=total, events=events)


def sim_proj(out: Path | None = None) -> dict:
    """The three forms of dsp_proj at the smallest shape and at 4 rows of the datapath of the smallest head."""
    rng = random.Random(11)
    base = Path(out) if out else WORK / "sim" / "proj"
    res = []

    def run(name, p, X, W, **kw):
        res.append(proj_case(name, p, X, W, out=base / name, **kw))

    def data(p, part=0, wpart=0):
        return ref.rnd(p["NTOK"], p["DM"], rng, p["AB"], part), ref.rnd(p["DM"], p["D"], rng, 8, wpart)

    for form in ("qk", "v", "out"):
        sm = proj_params(form, 4, 16, 8, 4, CH=2)                      # the smallest shape: chains of 2, a narrow load word
        run(f"{form}_small", sm, *data(sm, 3, 2))                      # small values: no saturation
        run(f"{form}_small_sat", sm, *data(sm))                        # the full range: the saturation at both ends
        run(f"{form}_small_gaps", sm, *data(sm, 2, 1), gaps=1)         # idle cycles in the load
    for form in ("qk", "v"):                                           # 4 rows of a Q, K or V projection at d_model 128
        bt = proj_params(form, 4, 128, 64, 8)
        run(f"{form}_dm128", bt, *data(bt, 2, 2))
        run(f"{form}_dm128_sat", bt, *data(bt))
    oh = proj_params("out", 4, 64, 128, 16)                            # 4 rows of the output projection at d_model 128
    run("out_dm128", oh, *data(oh, 3, 1))
    run("out_dm128_sat", oh, *data(oh))
    lo16, hi16 = -(1 << 15), (1 << 15) - 1
    const = lambda r, c, v: [[v] * c for _ in range(r)]               # noqa: E731
    run("out_ext_neg_neg", dict(oh, SHIFT=21), const(4, 64, lo16), const(64, 128, -128))   # the largest sum, 2^28: 128 -> 127
    run("out_ext_pos_neg", dict(oh, SHIFT=21), const(4, 64, hi16), const(64, 128, -128))   # the most negative sum: -128
    run("out_ext_mixed", dict(oh, SHIFT=14), [[hi16 if k % 2 else lo16 for k in range(64)] for _ in range(4)],
        [[-128 if (k + j) % 2 else 127 for j in range(128)] for k in range(64)])
    qk = proj_params("qk", 4, 128, 64, 8)
    run("qk_ext_neg_neg", qk, const(4, 128, -128), const(128, 64, -128))                   # 2^21 >> 2: the upper limit
    run("qk_exact", dict(qk, SHIFT=9), const(4, 128, -128), [[-128 if j % 2 else 127 for j in range(64)] for _ in range(128)])
    sm = proj_params("out", 4, 16, 8, 4, CH=2)
    X2, W2 = data(sm, 2, 1)
    run("out_reset_gemm", sm, *data(sm, 2, 1), reset_after=8, X2=X2, W2=W2)                # a reset in the GEMM, then new data
    wrong = sum(r["wrong"] for r in res)
    print(f"proj: {len(res)} cases, {sum(r['words'] for r in res)} words, {wrong} wrong", flush=True)
    return dict(cases=res, wrong=wrong)


# ---- dimm.v -------------------------------------------------------------------------------------------------------------
DIMM_PARAMS = ("M", "K", "N", "TN", "CH", "Q", "A_SLOTS", "B_SLOTS", "TRANS_B", "SHIFT", "OW", "A_UNS", "CPW", "AB", "BB")
DIMM_SRC = [HERE / "dimm.v"]


def dimm_params(form: str, M: int, K: int, N: int, TN: int, CH: int = 4, Q: int = 8, A_SLOTS: int = 2, B_SLOTS: int = 8,
                TRANS_B: int = 1, CPW: int = 1, bkv: int = 16) -> dict:
    """The parameters of dsp_dimm for one form of ref.dimm_form at a shape: the raw output of the exact sum."""
    f = ref.dimm_form(form, bkv)
    return dict(M=M, K=K, N=N, TN=TN, CH=CH, Q=Q, A_SLOTS=A_SLOTS, B_SLOTS=B_SLOTS, TRANS_B=TRANS_B, SHIFT=0, OW=f["OW"],
                A_UNS=f["A_UNS"], CPW=CPW, AB=f["AB"], BB=f["BB"])


def dimm_period(p: dict) -> int:
    """The cycles between two jobs that are queued back to back: the rows and the block copy (tb/check_dimm.py)."""
    rw = (p["K"] if p["TRANS_B"] else p["N"]) // p["Q"]
    return p["M"] * (p["N"] // p["TN"]) + rw // p["CPW"] - 1


def dimm_case(name: str, p: dict, A: list, B: list, jobs: list, early: int = 0, gaps: int = 0, reset_after: int = 0,
              period: int | None = None, out: Path | None = None) -> dict:
    """dsp_dimm in iverilog: each value of each job in row order against ref.dimm, one take and one done for each job,
    and the period of the jobs if `period` is given. A: the A matrices in stream order (A_SLOTS = 0: one for each
    job). B: the blocks in stream order. jobs: (a, b) pairs. reset_after > 0: a reset that many cycles after the first
    job, then the stimulus again; the words after the reset must be those of all jobs."""
    d = Path(out) if out else WORK / "sim" / "dimm" / name
    d.mkdir(parents=True, exist_ok=True)
    M, K, N, TN, Q, AB, BB, OW = (p[k] for k in ("M", "K", "N", "TN", "Q", "AB", "BB", "OW"))
    NT = N // TN
    rows_b = lambda blk: [[blk[k][n] for k in range(K)] for n in range(N)] if p["TRANS_B"] else [list(r) for r in blk]   # noqa: E731
    a_w = [pack(row[i:i + Q], AB) for mat in A for row in mat for i in range(0, K, Q)]
    b_w = [pack(row[i:i + Q], BB) for blk in B for row in rows_b(blk) for i in range(0, len(row), Q)]
    hexfile(d / "a.hex", a_w, Q * AB)
    hexfile(d / "b.hex", b_w, Q * BB)
    (d / "ja.hex").write_text("".join(f"{a:x}\n" for a, _ in jobs))
    (d / "jb.hex").write_text("".join(f"{b:x}\n" for _, b in jobs))
    params = dict({k: p[k] for k in DIMM_PARAMS}, AMAX=max(1, len(a_w)), BMAX=max(1, len(b_w)), JMAX=max(1, len(jobs)))
    iverilog("tb_dsp_dimm", [TB / "tb_dsp_dimm.v", *DSP_MODELS, *DIMM_SRC], d, params,
             dict(na=len(a_w), nb=len(b_w), nj=len(jobs), early=early, gaps=gaps, reset_after=reset_after))
    lines = [ln.split() for ln in (d / "c.out").read_text().splitlines() if ln.strip()]
    ev = lines[max(i for i, ln in enumerate(lines) if ln[0] == "r") + 1:]
    wc = [int(e[1]) for e in ev if e[0] == "w"]
    got = [None if hexword(e[2]) is None else unpack(hexword(e[2]), TN, OW) for e in ev if e[0] == "w"]
    taken = [int(e[1]) for e in ev if e[0] == "j"]
    dones = [e for e in ev if e[0] == "d"]
    want = []
    for i, (a, b) in enumerate(jobs):
        C = ref.dimm(A[i] if p["A_SLOTS"] == 0 else A[a], B[b], OW)
        want += [row[t * TN:(t + 1) * TN] for row in C for t in range(NT)]
    wrong = sum(g != w for g, w in zip(got, want)) + abs(len(got) - len(want)) + abs(len(dones) - len(jobs)) \
        + abs(len(taken) - len(jobs))
    wpj = M * NT
    last = [wc[(i + 1) * wpj - 1] for i in range(len(jobs)) if (i + 1) * wpj <= len(wc)]
    periods = [b - a for a, b in zip(last, last[1:])]
    if period is not None and (not periods or any(x != period for x in periods)):
        wrong += 1
    cycles = last[0] - taken[0] if last and taken else None
    print(f"dimm {name:<16} M {M:>3} K {K:>3} N {N:>3} TN {TN:>2} CH {p['CH']} Q {Q:>2} AB {AB:>2} BB {BB:>2} OW {OW} U {p['A_UNS']} "
          f"CPW {p['CPW']}: {len(jobs)} jobs, {len(got):>4} words, {wrong} wrong, {cycles} cycles, period "
          f"{periods[-1] if periods else None}", flush=True)
    return dict(name=name, jobs=len(jobs), words=len(got), wrong=wrong, cycles=cycles, periods=periods)


def sim_dimm(out: Path | None = None) -> dict:
    """The three forms of dsp_dimm: the instances of the smallest head, small shapes, the limits of the values, idle
    cycles, early jobs and a reset."""
    rng = random.Random(12)
    base = Path(out) if out else WORK / "sim" / "dimm"
    res = []

    def mats(p, n, lo=None, hi=None):
        """n matrices of A and the B blocks: random values of the full range, or each value `lo` / `hi` by turns."""
        if lo is None:
            a = lambda: (ref.urnd if p["A_UNS"] else ref.rnd)(p["M"], p["K"], rng, p["AB"])     # noqa: E731
            return [a() for _ in range(n)], [ref.rnd(p["K"], p["N"], rng, p["BB"]) for _ in range(p["B_SLOTS"])]
        return ([[[lo[0]] * p["K"] for _ in range(p["M"])], [[hi[0]] * p["K"] for _ in range(p["M"])]][:n],
                [[[(lo[1], hi[1])[b % 2]] * p["N"] for _ in range(p["K"])] for b in range(p["B_SLOTS"])])

    def run(name, p, jobs, A=None, B=None, **kw):
        if A is None:
            A, B = mats(p, len(jobs) if p["A_SLOTS"] == 0 else p["A_SLOTS"])
        res.append(dimm_case(name, p, A, B, jobs, out=base / name, **kw))

    def all_jobs(p):
        return [(0, b) for b in range(p["B_SLOTS"])] if p["A_SLOTS"] == 0 else \
            [(a, b) for a in range(p["A_SLOTS"]) for b in range(p["B_SLOTS"])]

    # the instances of the smallest head at 128x64 (S 64, D 64, 16 keys, Q 8, 32 O lanes), the jobs back to back
    qh = dimm_params("qk_hyb", 64, 64, 16, 8, B_SLOTS=4)
    qd = dimm_params("qk_dsp", 64, 64, 16, 8, B_SLOTS=4)
    pv = dimm_params("pv", 64, 16, 64, 32, A_SLOTS=0, B_SLOTS=4, TRANS_B=0)
    for name, p in (("qk_hyb", qh), ("qk_dsp", qd), ("pv", pv)):
        run(name, p, all_jobs(p), period=dimm_period(p))
    pc = dict(pv, CPW=2)                                               # the half-row copy of the PV instance
    run("pv_cpw2", pc, all_jobs(pc), period=dimm_period(pc))
    p32 = dimm_params("pv", 8, 32, 64, 64, Q=32, A_SLOTS=0, B_SLOTS=2, TRANS_B=0, bkv=32)   # 32 keys in a block (C = 256)
    run("pv_bkv32", p32, all_jobs(p32), period=dimm_period(p32))
    q32 = dimm_params("qk_dsp", 8, 64, 32, 32, Q=32, B_SLOTS=2)
    run("qk_dsp_bkv32", q32, all_jobs(q32), period=dimm_period(q32))
    # the limits of the values: the largest and the most negative sum of each wide form
    lo13, hi13, top17 = -(1 << 12), (1 << 12) - 1, (1 << 17) - 1
    qe = dict(qd, M=4, B_SLOTS=2)
    run("qk_dsp_ext_neg", qe, [(0, 0), (0, 1), (1, 0), (1, 1)], *mats(qe, 2, (lo13, lo13), (hi13, hi13)))   # 2^30, and its sign
    pe = dict(pv, M=4, B_SLOTS=2)
    run("pv_ext", pe, [(0, 0), (0, 1)], *mats(pe, 2, (top17, -128), (top17, 127)))                     # P at 2^17 - 1
    # small shapes of each wide form: chains of 2, words of 4 values; idle cycles, early jobs, a reset in a job
    sq = dimm_params("qk_dsp", 4, 8, 4, 2, CH=2, Q=4, B_SLOTS=2)
    run("qk_dsp_small", sq, [(0, 0), (0, 1), (1, 0), (1, 1), (1, 1), (0, 1)], gaps=1)
    run("qk_dsp_early", sq, all_jobs(sq), early=1, gaps=1)
    run("qk_dsp_reset", sq, [(0, 0), (1, 1)], reset_after=6)
    sp = dimm_params("pv", 4, 8, 16, 4, CH=2, Q=4, A_SLOTS=0, B_SLOTS=2, TRANS_B=0)
    run("pv_small", sp, [(0, 0), (0, 1), (0, 0), (0, 1)], gaps=1)
    run("pv_small_cpw4", dict(sp, CPW=4), [(0, 0), (0, 1), (0, 0), (0, 1)], period=dimm_period(dict(sp, CPW=4)))
    run("pv_reset", sp, [(0, 0), (0, 1)], reset_after=8)
    one = dimm_params("qk_dsp", 8, 16, 8, 8, B_SLOTS=2)                # TN = N: one word in a row
    run("qk_dsp_one_word", one, all_jobs(one), period=dimm_period(one))
    wrong = sum(r["wrong"] for r in res)
    print(f"dimm: {len(res)} cases, {sum(r['words'] for r in res)} words, {wrong} wrong", flush=True)
    return dict(cases=res, wrong=wrong)


# ---- softmax.v ----------------------------------------------------------------------------------------------------------
SOFTMAX_PARAMS = ("S", "BKV", "N", "D", "C", "OW", "LN", "SO", "FS", "SB", "OB", "CSH", "CC", "CE")
SOFTMAX_SRC = [HERE / "softmax.v"]


def softmax_case(name: str, cfg: dict, s, V=None, op=None, out: Path | None = None) -> dict:
    """dsp_softmax in iverilog: each word of P and of O against ref.softmax. s: the scores (blocks, rows, BKV).
    The o_part values are P V of each block for V (N, D), as the PV DIMM gives them, or the given op (blocks, rows, D).
    With V, the line also gives the largest error of O against a float64 softmax of the same scores, in LSB of V."""
    d = Path(out) if out else WORK / "sim" / "softmax" / name
    d.mkdir(parents=True, exist_ok=True)
    S, BKV, N, D, Q, TO, SB, OB, OW = (cfg[k] for k in ("S", "BKV", "N", "D", "Q", "TO", "SB", "OB", "OW"))
    B, WPR = N // BKV, BKV // Q
    s = np.asarray(s, dtype=np.int64)
    if op is None:
        P0 = ref.softmax(s, np.zeros((B, S, D), dtype=np.int64), cfg)["P"]          # P does not depend on o_part
        op = np.stack([P0[b] @ np.asarray(V, dtype=np.int64)[b * BKV:(b + 1) * BKV] for b in range(B)])
    r = ref.softmax(s, op, cfg)
    hexfile(d / "s.hex", [pack(s[b][q][w * Q:(w + 1) * Q].tolist(), SB) for b in range(B) for q in range(S) for w in range(WPR)],
            Q * SB)
    hexfile(d / "op.hex", [pack(op[b][q][w * TO:(w + 1) * TO].tolist(), OW) for b in range(B) for q in range(S)
                           for w in range(WPR)], TO * OW)
    iverilog("tb_dsp_softmax", [TB / "tb_dsp_softmax.v", *DSP_MODELS, *SOFTMAX_SRC], d, {k: cfg[k] for k in SOFTMAX_PARAMS})
    want_p = [pack(r["P"][b][q][w * Q:(w + 1) * Q].tolist(), ref.PB) for b in range(B) for q in range(S) for w in range(WPR)]
    want_y = [pack(r["O"][q][w * TO:(w + 1) * TO].tolist(), OB) for q in range(S) for w in range(WPR)]
    got_p = [hexword(x) for x in (d / "p.out").read_text().split()]
    lines = (d / "y.out").read_text().splitlines()
    got_y = [hexword(ln) for ln in lines if ln and not ln.startswith("cycles")]
    cycles = next((int(ln.split()[1]) for ln in lines if ln.startswith("cycles")), None)
    bad_p = sum(a != b for a, b in zip(got_p, want_p)) + abs(len(got_p) - len(want_p))
    bad_y = sum(a != b for a, b in zip(got_y, want_y)) + abs(len(got_y) - len(want_y))
    err = ""
    if V is not None:
        fl = ref.pb.float_o(s.transpose(1, 0, 2).reshape(S, N), V, ref.pb.rho(SB, ref.KE), ref.KE)
        e = float(np.abs(r["O"] / 2.0 ** (OB - ref.VB) - fl).max())
        err = f"; O against float64: {e:.3f} LSB of V"
    print(f"softmax {name:<18} S {S:>3} BKV {BKV:>2} N {N:>4} D {D:>2} C {cfg['C']:>3} SB {SB} OB {OB:>2}: P {len(got_p):>5} words, "
          f"{bad_p} wrong; O {len(got_y):>3} words, {bad_y} wrong; {cycles} cycles{err}", flush=True)
    return dict(name=name, words_p=len(got_p), wrong_p=bad_p, words_o=len(got_y), wrong_o=bad_y, cycles=cycles,
                wrong=bad_p + bad_y, words=len(got_p) + len(got_y))


def sim_softmax(out: Path | None = None) -> dict:
    """dsp_softmax with the scores of each head: the softmax of the smallest head, small shapes, a row shorter than
    the window, one word in a row, 32 keys in a block, 2,048 keys, and the limits of the scores and of O."""
    rng = np.random.default_rng(13)
    base = Path(out) if out else WORK / "sim" / "softmax"
    res = []

    def run(name, cfg, s, **kw):
        res.append(softmax_case(name, cfg, s, out=base / name, **kw))

    for head in ("hybrid", "dsp"):
        sb = ref.score_bits(head)                                      # the scores of the head at d = 64: 22 or 32 bits
        small = ref.softmax_cfg(head, 16, 8, 32, 16, 16, sb)
        B, S, BKV, N, D, SB = 4, 16, 8, 32, 16, small["SB"]
        nat, top = ref.score_lsb_per_nat(SB), (1 << (SB - 1)) - 1
        V = rng.integers(-128, 128, (N, D))
        gauss = lambda sd, shape: np.rint(rng.normal(0, sd * nat, shape)).astype(np.int64).clip(-top - 1, top)   # noqa: E731
        run(f"{head}_small", small, gauss(2, (B, S, BKV)), V=V)
        run(f"{head}_near_max", small, rng.integers(-3, 4, (B, S, BKV)), V=V)              # distances of a few LSB
        run(f"{head}_all_equal", small, np.full((B, S, BKV), 5), V=np.full((N, D), -128))   # O = -128: the lower limit
        run(f"{head}_all_equal_p", small, np.full((B, S, BKV), -7), V=np.full((N, D), 127))
        one = np.full((B, S, BKV), -top - 1)                                                # one key far over the others
        one[rng.integers(0, B, S), np.arange(S), rng.integers(0, BKV, S)] = top
        run(f"{head}_one_key", small, one, V=V)
        run(f"{head}_extremes", small, rng.choice([-top - 1, top], (B, S, BKV)), V=V)
        rise = gauss(0.5, (B, S, BKV)) + (np.arange(B) * 3 * nat).astype(np.int64)[:, None, None]   # the maximum rises 3 nat
        run(f"{head}_rising", small, rise.clip(-top - 1, top), V=V)                         # in each block
        run(f"{head}_falling", small, rise[::-1].clip(-top - 1, top), V=V)
        run(f"{head}_tail", small, np.where(rng.random((B, S, BKV)) < 0.1, 0, -int(12.5 * nat)), V=V)   # P near 1 LSB
        lim = 1 << (small["OW"] - 3)                                                        # o_part that is not P V
        run(f"{head}_free_op", small, gauss(2, (B, S, BKV)), op=rng.integers(-lim, lim, (B, S, D)))
        full = ref.softmax_cfg(head, 64, 16, 128, 64, 64)                                   # the softmax of the smallest head
        run(f"{head}_n128", full, gauss(3, (8, 64, 16)), V=rng.integers(-128, 128, (128, 64)))
        short = ref.softmax_cfg(head, 32, 16, 32, 32, 64, sb)                               # S < I
        run(f"{head}_short_S", short, gauss(3, (2, 32, 16)), V=rng.integers(-128, 128, (32, 32)))
        wpr1 = ref.softmax_cfg(head, 16, 16, 32, 16, 128, sb)                               # one word in a row
        run(f"{head}_wpr1", wpr1, gauss(3, (2, 16, 16)), V=rng.integers(-128, 128, (32, 16)))
        b32 = ref.softmax_cfg(head, 16, 32, 64, 64, 256)                                    # 32 keys in a block (C = 256)
        run(f"{head}_bkv32", b32, gauss(3, (2, 16, 32)), V=rng.integers(-128, 128, (64, 64)))
        long = ref.softmax_cfg(head, 16, 16, 2048, 16, 16, sb)                              # 2,048 keys: l of 28 bits
        low = ref.softmax_cfg(head, 16, 8, 32, 16, 16)                                      # the scores of d = 16: 20 or 30 bits
        natl = ref.score_lsb_per_nat(low["SB"])
        run(f"{head}_d16_scores", low, np.rint(rng.normal(0, 3 * natl, (B, S, BKV))).astype(np.int64), V=V)
        Vl = rng.integers(-128, 128, (2048, 16))
        run(f"{head}_n2048", long, gauss(3, (128, 16, 16)), V=Vl)
        run(f"{head}_n2048_equal", long, np.zeros((128, 16, 16), dtype=np.int64), V=np.full((2048, 16), -128))
        ramp = (np.arange(128) * 0.02 * nat).astype(np.int64)[:, None, None] + gauss(0.3, (128, 16, 16))
        run(f"{head}_n2048_rising", long, ramp.clip(-top - 1, top), V=Vl)
    wrong = sum(r["wrong"] for r in res)
    print(f"softmax: {len(res)} cases, {sum(r['words'] for r in res)} words, {wrong} wrong", flush=True)
    return dict(cases=res, wrong=wrong)


# ---- attention.v: attn_core ---------------------------------------------------------------------------------------------
CORE_SRC = [HERE / f for f in ("softmax.v", "dimm.v", "attention.v")]
CORE_DONE = 4                                      # done comes this many cycles after the last O word
HEAD_RATE = {"dsp": 8, "hybrid": 10}               # the row pace of each head, in cycles


def core_case(name: str, head: str, shape: dict, Qm, Km, Vm, rate: int | None = None, spread: int = 0, gaps: int = 0,
              rpc: int = 0, start_at: int = 0, rows_at: int = 1, reset_after: int = 0, second=None, out: Path | None = None,
              src: list | None = None, quiet: bool = False) -> dict:
    """attn_core in iverilog: each word of O in the order of the core against ref.core; no read of an empty FIFO and
    no write to a full FIFO; one start, one softmax start for each run, done CORE_DONE cycles after the last word, busy
    from the cycle after start to done. shape: NSEQ, D, BKV, R, C. reset_after > 0: a reset that many cycles after
    start, then the stimulus again on second = (Q2, K2, V2); the reset must come in a run."""
    d = Path(out) if out else WORK / "sim" / "core" / name
    d.mkdir(parents=True, exist_ok=True)
    rate = HEAD_RATE[head] if rate is None else rate
    data = second if reset_after else (Qm, Km, Vm)
    r = ref.core(*data, head, **shape)
    g, cfg = r["g"], r["cfg"]
    Q, TO, OB, qb = g["Q"], g["TO"], cfg["OB"], ref.QK_BITS[head]

    def rows(tag, mats):
        for nm, M, bits in zip("qkv", mats, (qb, qb, 8)):
            hexfile(d / f"{nm}{tag}.hex", [pack(list(row[i:i + Q]), bits) for row in np.asarray(M).tolist()
                                           for i in range(0, g["D"], Q)], Q * bits)

    rows("", (Qm, Km, Vm))
    if reset_after:
        rows("2", second)
    params = dict(shape, OW=21, FS=7, CH=4, RATE=rate, SPREAD=spread, RPC=rpc, QB=qb, OB=OB)
    iverilog("tb_attn_core", [TB / "tb_attn_core.v", *DSP_MODELS, *(src or CORE_SRC)], d, params,
             dict(start_at=start_at, rows_at=rows_at, gaps=gaps, reset_after=reset_after))
    lines = [ln.split() for ln in (d / "o.out").read_text().splitlines() if ln.strip()]
    ev_all = [ln for ln in lines if ln[0] in "rsmlwdb"]
    meta = {ln[0]: [int(x) for x in ln[1:]] for ln in lines if ln[0] in ("under", "over", "max", "slack", "param")}
    last = max(i for i, ln in enumerate(ev_all) if ln[0] == "r")
    pre, ev = ev_all[:last], ev_all[last + 1:]
    cyc = {k: [int(e[1]) for e in ev if e[0] == k] for k in "smlwd"}
    got = [hexword(e[2]) for e in ev if e[0] == "w"]
    want = [pack(row[w * TO:(w + 1) * TO], OB) for row in r["O"].tolist() for w in range(g["D"] // TO)]
    bad = sum(a != b for a, b in zip(got, want)) + abs(len(got) - len(want))
    busy = [(int(e[1]), e[2]) for e in ev if e[0] == "b"]
    events = bool(got) and len(cyc["s"]) == 1 and len(cyc["m"]) == g["RB"] and len(cyc["d"]) == 1 \
        and cyc["d"][0] == cyc["w"][-1] + CORE_DONE and busy == [(cyc["s"][0] + 1, "1"), (cyc["d"][0] + 1, "0")]
    under, over = meta.get("under", [-1] * 3), meta.get("over", [-1] * 3)
    monitors = sum(abs(x) for x in under + over)
    landed = (not reset_after) or (any(e[0] == "m" for e in pre) and not any(e[0] == "d" for e in pre))
    wrong = bad + (0 if events else 1) + monitors + (0 if landed else 1)
    cycles = cyc["d"][0] - cyc["s"][0] if cyc["d"] and cyc["s"] else None
    e = float(np.abs(r["O"] / 2.0 ** (OB - ref.VB) - ref.float_core(*data, head, shape["NSEQ"], shape["D"])).max())
    line = (f"core {name:<20} n {shape['NSEQ']:>3} d {shape['D']:>2} {shape['R']}x{shape['C']} QB {qb:>2} OB {OB:>2} rate {rate:>2}: "
            f"{len(got):>4} words, {wrong} wrong, {cycles} cycles, fifo max {'/'.join(str(x) for x in meta.get('max', []))}, slack "
            f"{'/'.join(str(x) for x in meta.get('slack', []))}" + ("" if events else ", PROTOCOL")
            + ("" if not monitors else f", FIFO under {under} over {over}") + ("" if landed else ", the reset MISSED the run")
            + f"; O against float64: {e:.3f} LSB of V")
    if not quiet:
        print(line, flush=True)
    return dict(name=name, words=len(got), wrong=wrong, cycles=cycles, events=events, under=under, over=over, line=line,
                float_err=e)


def sim_core(out: Path | None = None, jobs: int = 8, heads: tuple = ("dsp",), src: list | None = None) -> dict:
    """attn_core with the widths of a head: the core of the smallest head, small cores, the limits of Q, K and V,
    idle cycles, a late start, a reset in a run, 4 softmax runs, and the core at C = 256 (32 keys in a block).
    heads: the widths (default: the DSP-only head; the driver of hybrid/full_precision/ gives "hybrid"). src: the
    files that hold attn_core and its kernels (default: this folder)."""
    base = Path(out) if out else WORK / "sim" / "core"
    todo = []

    def add(name, head, shape, seed, lim=False, **kw):
        rng = random.Random(seed)
        n, dd, qb = shape["NSEQ"], shape["D"], ref.QK_BITS[head]
        if lim:                                                        # each value at one of the two limits of its width
            pick = lambda bits: [[rng.choice((-(1 << (bits - 1)), (1 << (bits - 1)) - 1)) for _ in range(dd)] for _ in range(n)]   # noqa: E731
            mats = lambda: (pick(qb), pick(qb), pick(8))               # noqa: E731
        else:
            mats = lambda: (ref.rnd(n, dd, rng, qb), ref.rnd(n, dd, rng, qb), ref.rnd(n, dd, rng, 8))   # noqa: E731
        first = mats()
        if kw.get("reset_after"):
            kw["second"] = mats()
        todo.append((f"{head}_{name}", head, shape, *first, kw))

    sh = lambda n, dd, bkv=16, r=128, c=64: dict(NSEQ=n, D=dd, BKV=bkv, R=r, C=c)   # noqa: E731
    for head in heads:
        slow = head == "hybrid"                                        # the Hybrid head gives a row in 10 cycles
        add("n128_d64", head, sh(128, 64), 11)                         # the core of the smallest head
        add("n128_d64_b", head, sh(128, 64), 13, rpc=10 if slow else 0)
        add("n32_d32", head, sh(32, 32), 17, rate=10 if slow else 4, spread=int(slow))
        add("n128_d16", head, sh(128, 16), 19, rate=10 if slow else 2, spread=int(slow))
        add("n256_d64", head, sh(256, 64), 23)                         # 4 softmax runs, 16 blocks
        add("limits", head, sh(128, 64), 29, lim=True)
        add("reset_run0", head, sh(128, 64), 41, reset_after=1500)
        add("gaps", head, sh(128, 64), 47, gaps=1)
        add("start_last", head, sh(128, 64), 59, start_at=1400)
        add("rows_late", head, sh(32, 32), 67, rate=10 if slow else 4, spread=int(slow), rows_at=700)
        add("c256", head, sh(128, 64, 32, 512, 256), 71)               # C = 256: 32 values in a word, 32 keys in a block
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        futs = [ex.submit(core_case, name, head, shape, q, k, v, out=base / name, quiet=True, src=src, **kw)
                for name, head, shape, q, k, v, kw in todo]
        res = []
        for f in futs:                                                 # the lines in the order of the cases
            res.append(f.result())
            print(res[-1]["line"], flush=True)
    wrong = sum(r["wrong"] for r in res)
    print(f"core: {len(res)} cases, {sum(r['words'] for r in res)} words, {wrong} wrong", flush=True)
    return dict(cases=res, wrong=wrong)


# ---- attention.v: the head with the output projection -------------------------------------------------------------------
HEAD_SRC = [HERE / f for f in ("softmax.v", "dimm.v", "proj.v", "attention.v")]
HEAD_PARAMS = ("NSEQ", "DM", "D", "BKV", "R", "C", "OW", "FS", "CH")


def head_case(name: str, variant: str, p: dict, X, W3, Wo, src: list | None = None, out: Path | None = None) -> dict:
    """A head with the output projection in iverilog, on the testbench of today (tb/tb_attention_o.v: the pins of the
    top are those of today's head): each word of Y against ref.head; one start, done one cycle after the last word, no
    word after done, no write to a full o_rows FIFO, no crossbar error. src: the files of the head (default: the
    DSP-only head of this folder)."""
    sys.path.insert(0, str(STUDY / "tb"))
    import check_attention as ca
    import check_attention_o as cao
    d = Path(out) if out else WORK / "sim" / "head" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "o.out").write_text("")
    ca.write_inputs(d, variant, p, X, W3)
    cao.write_wo(d, variant, p, Wo)
    r = ref.head(variant, p, X, W3, Wo)
    want, yw = cao.y_words(variant, p, r["Y"])
    log = d / "iverilog.log"
    defs = ["-DSIM", "-DHEAD_HYBRID"] if variant == "hybrid" else ["-DHEAD_DSP"]
    cmd = ["iverilog", "-g2012", "-s", "tb_attention_o", *defs, "-o", str(d / "tb.vvp"),
           *[f"-Ptb_attention_o.{k}={p[k]}" for k in HEAD_PARAMS], str(STUDY / "tb" / "tb_attention_o.v"),
           *[str(f) for f in DSP_MODELS], *[str(f) for f in (src or HEAD_SRC)]]
    t0 = time.time()
    with open(log, "w") as fh:
        for c in (cmd, ["vvp", "-n", str(d / "tb.vvp"), f"+dir={d}"]):
            if subprocess.run(c, stdout=fh, stderr=subprocess.STDOUT).returncode:
                raise SystemExit(f"run.py: {c[0]} failed, see {log}")
    lines = [ln.split() for ln in (d / "o.out").read_text().splitlines() if ln.strip()]
    ev = lambda k: [ln for ln in lines if ln[0] == k]                  # noqa: E731
    st, dn, w = ev("s"), ev("d"), ev("w")
    got = [hexword(x[2]) for x in w]
    meta = {ln[0]: int(ln[1]) for ln in lines if ln[0] in ("ovf", "omax", "err")}
    bad = sum(a != b for a, b in zip(got, want)) + abs(len(got) - len(want))
    s0 = int(st[0][1]) if st else None
    d0 = int(dn[0][1]) if dn else None
    late = sum(1 for x in w if d0 is not None and int(x[1]) >= d0)
    protocol = len(st) == 1 and len(dn) == 1 and not ev("stall") and bool(w) and d0 == int(w[-1][1]) + 1
    monitors = abs(meta.get("ovf", -1)) + abs(meta.get("err", -1))
    wrong = bad + late + (0 if protocol else 1) + monitors
    cycles = d0 - s0 if protocol else None
    flat = [v for row in r["Y"] for v in row]
    print(f"head {name:<12} {variant:<6} n {p['NSEQ']:>4} d_model {p['DM']:>4} d {p['D']:>2} {p['R']}x{p['C']}: {len(got)} words "
          f"of {yw} bits, {wrong} wrong, {cycles} cycles start to done, {sum(v in (-128, 127) for v in flat)} of {len(flat)} "
          f"values of Y at the limit, o_rows max {meta.get('omax')}, {time.time() - t0:.0f} s" + ("" if protocol else ", PROTOCOL")
          + ("" if not monitors else f", ovf {meta.get('ovf')} err {meta.get('err')}") + f" ({d})", flush=True)
    return dict(name=name, words=len(got), wrong=wrong, cycles=cycles, bad=bad, protocol=protocol, omax=meta.get("omax"))


def sim_head(out: Path | None = None, small: bool = False, variant: str = "dsp", src: list | None = None,
             dpe: str = "128x64") -> dict:
    """A head with the output projection at the smallest head of the plan: d_model 128, n = 128, d 64 (small: 32
    tokens, d_model 64, d 32). variant, src and dpe: the driver of hybrid/full_precision/ gives its head, its files
    and its crossbar size; the DSP-only head has the 128x64 tiling."""
    base = Path(out) if out else WORK / "sim" / "head"
    R, C = (int(x) for x in dpe.split("x"))
    bkv = 32 if C >= 256 else 16                                       # exp.md D19: 32 keys in a block at C = 256
    p, X, W3, Wo = ref.head_data(variant, *((32, 64, 32) if small else (128, 128, 64)), bkv, R, C)
    name = f"{variant}_n{p['NSEQ']}_dm{p['DM']}_{dpe}"
    r = head_case(name, variant, p, X, W3, Wo, src=src, out=base / name)
    return dict(cases=[r], wrong=r["wrong"])


# ---- nl.v ---------------------------------------------------------------------------------------------------------------
def nl_case(name: str, u: list, ub: int = 17, q: int = 8, gaps: int = 0, reset_at: int = 0, out: Path | None = None) -> dict:
    """nl_clb in iverilog on the values u (a whole number of words of q values): each P against
    precision_bounds.exp_unit, in order, and the latency of the first word (4 cycles). reset_at > 0: a reset after
    that many words; the words that were in the unit at the reset are lost, and each later word must be right."""
    d = Path(out) if out else WORK / "sim" / "nl" / name
    d.mkdir(parents=True, exist_ok=True)
    if not u or len(u) % q:
        raise ValueError(f"{len(u)} values: whole words of {q}")
    nwd = len(u) // q
    hexfile(d / "in.hex", [pack(u[w * q:(w + 1) * q], ub) for w in range(nwd)], q * ub)
    iverilog("tb_nl", [TB / "tb_nl.v", HERE / "nl.v"], d, dict(E=q, Q=q, UB=ub, NWD=nwd, GAPS=gaps, RESET_AT=reset_at))
    want = [pack(ref.pb.exp_unit(np.array(u[w * q:(w + 1) * q]), ref.PB, ref.KE).tolist(), ref.PB) for w in range(nwd)]
    lines = [ln.split() for ln in (d / "out.txt").read_text().splitlines() if ln.strip()]
    marks = {ln[0]: ln[1:] for ln in lines if ln[0] in ("in", "reset", "cycles")}
    got = [(hexword(ln[0]), int(ln[1])) for ln in lines if ln[0] not in ("in", "reset", "cycles")]
    if reset_at:                                                       # the words after the reset: the last ones
        cyc, wi = int(marks["reset"][0]), int(marks["reset"][1])
        got, want = [g for g in got if g[1] > cyc], want[wi:]
    wrong = sum(g[0] != w for g, w in zip(got, want)) + abs(len(got) - len(want))
    lat = got[0][1] - int(marks["in"][0]) if got and "in" in marks else None
    wrong += 0 if lat == 4 else 1
    print(f"nl {name:<12} UB {ub} Q {q}: {len(u):>6} values, {len(got):>5} words, {wrong} wrong, {lat} cycles through", flush=True)
    return dict(name=name, words=len(got), wrong=wrong, latency=lat)


def sim_nl(out: Path | None = None) -> dict:
    """The exp unit alone: each u of 17 bits, each u of 18 bits (6 integer bits), idle cycles and a reset."""
    rng = random.Random(14)
    base = Path(out) if out else WORK / "sim" / "nl"
    res = []
    for ub in (17, 18):
        u = list(range(1 << ub))
        rng.shuffle(u)
        res.append(nl_case(f"all_u{ub}", u, ub, gaps=1, out=base / f"all_u{ub}"))
    edge = [0, 1, 15, 16, 4095, 4096, 4097, 17 << 12, (18 << 12) - 1, 18 << 12, (18 << 12) + 1, 19 << 12, (1 << 17) - 1,
            255 << 4, 256 << 4, 2048]
    res.append(nl_case("edges", edge, out=base / "edges"))
    res.append(nl_case("one_lane", edge, q=1, out=base / "one_lane"))
    res.append(nl_case("reset", [rng.randrange(1 << 17) for _ in range(256)], reset_at=11, gaps=1, out=base / "reset"))
    wrong = sum(r["wrong"] for r in res)
    print(f"nl: {len(res)} cases, {sum(r['words'] for r in res)} words, {wrong} wrong", flush=True)
    return dict(cases=res, wrong=wrong)


# ---- the builds ---------------------------------------------------------------------------------------------------------
VTR_ROOT = STUDY / "work" / "full_precision" / "vtr_run"           # the builds of both heads: <head>/<d_model>[/<RxC>]
HEAD_TOP = {"dsp": "dsp_attention_o", "hybrid": "hybrid_attention_o"}
HEAD_DEPS = {"dsp": ("softmax.v", "dimm.v", "proj.v"), "hybrid": ("proj.v", "softmax.v", "dimm.v")}   # as scripts/gen.py
POINTS = (("dsp", "128x64", 128), ("dsp", "128x64", 768), ("hybrid", "128x64", 128), ("hybrid", "128x64", 768),
          ("hybrid", "512x256", 128), ("hybrid", "512x256", 768))    # the six builds of the plan (PLAN.md section 1)


def scripts_build():
    """scripts/build.py. It imports scripts/run.py by the name `run`, so the scripts folder comes first in the path."""
    sys.path.insert(0, str(STUDY / "scripts"))
    sys.path.insert(0, str(STUDY))
    import build
    return build


def dsp_count(variant: str, dm: int, d: int, bkv: int, R: int, C: int, full: bool = True) -> dict:
    """The DSPs of a head with the output projection, unit by unit. full: the full-precision RTL; else the RTL of
    dsp/ and hybrid/ (its sum is the count that scripts/mapping.py expects). A lane of a GEMM or of a DIMM has one
    DSP for each 4 values (int_sop_4) or for each 2 values (int_sop_2, a value above 8 bits)."""
    if variant not in HEAD_TOP:
        raise ValueError(f"head {variant!r}: one of {sorted(HEAD_TOP)}")
    q = min(R, C) // 8                                                 # values in one word of the core
    to = d * q // bkv                                                  # O lanes
    wide_qk = full and variant == "dsp"                                # Q and K of 13 bits
    out = dict(proj=3 * q * dm // 4 if variant == "dsp" else 0,        # Q, K, V: X and W are 8 bits in both designs
               oproj=(q * dm // d) * (d // 2 if full else d // 4) if variant == "dsp" else 0,   # O of 16 bits
               qk=q * (d // 2 if wide_qk else d // 4),
               pv=to * (bkv // 2 if full else bkv // 4),               # P of 17 bits
               softmax=(q + 1 + to + 1) if full else to + 1)           # u = d c of each score lane and of the carry
    return dict(out, total=sum(out.values()))


def vtr_source(variant: str, size: str, dm: int, folder: Path) -> dict:
    """The top of one build, written to folder/gen by the generator of scripts/ from the files of the full_precision
    folder of the head: path, top, arch, and the expected counts (the DSP count of dsp_count). The generator's file
    table has today's files again when this function ends."""
    build = scripts_build()
    gen = build.run.gen
    key = (variant, "attention_o")
    keep = gen.FILES[key], gen.STUDY_DEPS[key]
    gen.FILES[key] = (f"{variant}/full_precision/attention.v", HEAD_TOP[variant])
    gen.STUDY_DEPS[key] = tuple(f"{variant}/full_precision/{f}" for f in HEAD_DEPS[variant])
    try:
        src = build.source(variant, size, dm, folder / "gen")
    finally:
        gen.FILES[key], gen.STUDY_DEPS[key] = keep
    if "stop" in src:
        raise SystemExit(f"run.py: the mapping stops the build of {variant} {dm} {size}: {src['stop']}")
    R, C = (int(x) for x in size.split("x"))
    bkv = 32 if C >= 256 else 16
    old, new = dsp_count(variant, dm, ref.pb.DH, bkv, R, C, False), dsp_count(variant, dm, ref.pb.DH, bkv, R, C)
    if old["total"] != src["expected"]["dsp"]:                         # the unit counts are those of the mapping
        raise SystemExit(f"run.py: {variant} {dm} {size}: dsp_count gives {old['total']} DSPs for today's RTL, the mapping "
                         f"{src['expected']['dsp']}")
    return dict(src, expected=dict(src["expected"], dsp=new["total"]), dsps=new, dsps_today=old)


def vtr_build(variant: str, size: str, dm: int, dry: bool, root: Path | None = None) -> int:
    """One build: the top, the synthesis (with no cache of its key) and VPR for each seed, by scripts/build.py."""
    build = scripts_build()
    root = Path(root) if root else VTR_ROOT
    bd = build.status.build_dir(variant, size, dm, root)
    s = vtr_source(variant, size, dm, bd)
    print(f"vtr {variant} d_model {dm}" + ("" if variant == "dsp" else f" {size}") + f": top {s['top']}, {s['path']}\n"
          f"  arch {s['arch']}\n  folder {bd}\n  expected: {s['expected']['dpe']} crossbars, {s['expected']['dsp']} DSPs "
          f"({', '.join(f'{k} {v}' for k, v in s['dsps'].items() if k != 'total')}); today's RTL: {s['dsps_today']['total']} DSPs\n"
          f"  flow runs: 1 synthesis and {len(build.status.SEEDS)} VPR runs (seeds {', '.join(map(str, build.status.SEEDS))})"
          + ("; --dry: no flow starts" if dry else ""), flush=True)
    return build.run_build(variant, size, dm, root, dry=dry, src=s)


def vtr_records(root: Path | None = None) -> list:
    """The six points with the records of their seeds under `root`: tiles, the Fmax of each valid seed and its mean."""
    build = scripts_build()
    root = Path(root) if root else VTR_ROOT
    out = []
    for variant, size, dm in POINTS:
        recs = []
        for seed in build.status.SEEDS:
            f = build.status.seed_dir(variant, size, dm, seed, root) / "vtr.json"
            if f.exists():
                recs.append(json.loads(f.read_text()))
        ok = [r for r in recs if r.get("ok")]
        fmax = [r["flow"]["fmax_mhz"] for r in ok]
        res = (ok[0]["flow"].get("resources") or {}) if ok else {}
        out.append(dict(variant=variant, size=size, dm=dm, seeds=len(recs), valid=len(ok), tiles=ok[0].get("tiles") if ok else None,
                        fmax=sum(fmax) / len(fmax) if fmax else None, dsp=res.get("dsp_top"), clb=res.get("clb"),
                        mem=res.get("memory"), dpe=res.get("wc")))
    return out


def page_points() -> dict:
    """(variant, size, d_model) -> the row of results/attention_o_n2048.csv: the points of the page."""
    import csv
    rows = {}
    with open(STUDY / "results" / "attention_o_n2048.csv") as fh:
        for r in csv.DictReader(fh):
            v = {"DSP-only": "dsp", "Hybrid": "hybrid", "DPE-based": "dpe"}.get(r.get("head"), r.get("head"))
            size = r.get("dpe_size") or "none"                             # the DSP-only head has no crossbar: its tiling
            rows[(v, "128x64" if size == "none" else size, int(r["d_model"]))] = r
    return rows


def cycle_terms(variant: str, n: int, d: int = 64) -> dict:
    """The terms that the full-precision RTL adds to the counter model of scripts/dsp_cycles.py: run_more, the divider
    of the reciprocal in each softmax run (LCB + 3 cycles more than the LOG table); lat_more, one more register in
    the chain sum of the QK^T DIMM when a lane has more than 4 chains (the DSP-only head); o_vpd, the values on one
    DSP of the DSP-only output projection (2: one more level in its adder tree)."""
    lcb = ref.pb.scale_bits(ref.HEADS[variant]["OB"], n, ref.PB)
    chains = d // (2 if variant == "dsp" else 4) // 4                  # chains of 4 DSPs in one lane of the QK^T DIMM
    return dict(run_more=lcb + 3, lat_more=1 if chains > 4 else 0, o_vpd=2 if variant == "dsp" else 4)


def new_cycles(variant: str, dm: int, size: str, n: int = 2048) -> dict:
    """The cycles from start to done of a head with the output projection: `today`, the counter model of today's head
    (scripts/dsp_cycles.py), and `new`, the same model with the terms of cycle_terms. The head simulations at n = 128
    and the core simulations check the terms (tb/test_full_precision.py)."""
    scripts_build()
    import dsp_cycles
    R, C = (int(x) for x in size.split("x"))
    d = ref.pb.DH
    today = dsp_cycles.cycles_o(variant, n, dm, d, R, C)
    new = dsp_cycles.cycles_o(variant, n, dm, d, R, C, **cycle_terms(variant, n, d))
    return dict(today=today["cycles"], new=new["cycles"], runs=today["RB"], starved=new["starved"])


def dpe_adp() -> dict:
    """(size, d_model) -> the ADP of the DPE-based head of the page at n = 2048 (results/attention_sweep.csv)."""
    import csv
    with open(STUDY / "results" / "attention_sweep.csv") as fh:
        return {(r["dpe_size"], int(r["d_model"])): float(r["tiles"]) * float(r["cycles"]) / float(r["fmax_mhz"])
                for r in csv.DictReader(fh)
                if r["head"] == "DPE-based" and r["n"] == "2048" and r["tiles"] and r["cycles"] and r["fmax_mhz"]}


def table(root: Path | None = None) -> int:
    """The six points: the full-precision builds against the points of the page, then each built head against the
    DPE-based head of the page. ADP = tiles x cycles / Fmax."""
    page, base, built = page_points(), dpe_adp(), []
    print("point                      tiles today -> new      Fmax MHz today -> new   cycles today -> new   ADP new / today   seeds")
    for r in vtr_records(root):
        today = page.get((r["variant"], r["size"], r["dm"]), {})
        cyc = new_cycles(r["variant"], r["dm"], r["size"])
        name = f"{r['variant']} {r['dm']}" + ("" if r["variant"] == "dsp" else f" {r['size']}")
        t0, f0 = float(today.get("tiles") or 0), float(today.get("fmax_mhz") or 0)
        if r["valid"]:
            a1, a0 = r["tiles"] * cyc["new"] / r["fmax"], (t0 * cyc["today"] / f0 if t0 and f0 else float("nan"))
            print(f"{name:<24} {t0:>9,.0f} -> {r['tiles']:>7,}   {f0:>9.1f} -> {r['fmax']:>6.1f}   {cyc['today']:>9,} -> {cyc['new']:>8,}"
                  f"   {a1 / a0:>8.3f}          {r['valid']} of {r['seeds']} valid")
            built += [(name, sz, a0 / base[(sz, r["dm"])], a1 / base[(sz, r["dm"])])     # the DSP-only head: both crossbars
                      for sz in (("128x64", "512x256") if r["variant"] == "dsp" else (r["size"],)) if (sz, r["dm"]) in base]
        else:
            print(f"{name:<24} {t0:>9,.0f} ->  no build  {f0:>9.1f} ->  none    {cyc['today']:>9,} -> {cyc['new']:>8,}        none          "
                  f"{r['seeds']} records")
    if built:
        print("\nADP of the head / ADP of the DPE-based head of the page (below 1: the head is better)")
        print("point                    DPE-based   today -> new")
        for name, sz, r0, r1 in built:
            print(f"{name:<24} {sz:<9} {r0:>7.3f} -> {r1:.3f}")
    return 0


SIMS = {"modes": sim_modes, "proj": sim_proj, "dimm": sim_dimm, "softmax": sim_softmax, "nl": sim_nl, "core": sim_core,
        "head": sim_head}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="step", required=True)
    sub.add_parser("ref").add_argument("module", choices=sorted(ref.SHOW))
    sm = sub.add_parser("sim")
    sm.add_argument("module", choices=sorted(SIMS))
    sm.add_argument("--jobs", type=int, default=8, help="the cases of `sim core` that run together (default 8)")
    sm.add_argument("--small", action="store_true", help="`sim head`: 32 tokens, d_model 64, d 32")
    v = sub.add_parser("vtr")
    v.add_argument("point", choices=("smoke", *sorted({str(dm) for hd, _, dm in POINTS if hd == "dsp"})),
                   help="smoke, or the d_model of a build")
    v.add_argument("--dry", action="store_true", help="print the top, the arch file and the folder; start no flow")
    sub.add_parser("table")
    a = ap.parse_args(argv)
    if a.step == "ref":
        print(ref.show(a.module))
        return 0
    if a.step == "sim":
        r = sim_core(jobs=a.jobs) if a.module == "core" else sim_head(small=a.small) if a.module == "head" else SIMS[a.module]()
        return 1 if r["wrong"] else 0
    if a.step == "table":
        return table()
    return vtr_smoke(a.dry) if a.point == "smoke" else vtr_build("dsp", "128x64", int(a.point), a.dry)


if __name__ == "__main__":
    sys.exit(main())
