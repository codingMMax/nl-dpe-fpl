#!/usr/bin/env python3
"""check_core.py: side study, common. Runs the attention core attn_core (design_notes.md step 6: the QK and PV DSP DIMMs,
the softmax, three FIFOs, the sequencer) in iverilog and compares every word of O, in the order the core emits it, with
the composed integer reference head_ref.py. A case also fails on any FIFO event the testbench's monitors count (a strobe
that found a FIFO empty, a push into a full one) and on the event protocol (one softmax start per run, done 4 cycles
after the last O word, busy from the cycle after start to done). Prints one line per case: words, wrong, the cycles
start -> done, each softmax run's start and the last row word (cycles after start), the FIFOs' largest occupancy
(scores / P / o_part) and the fewest cycles a word had been ready when the softmax took it (scores / o_part; 0 = just in
time). A shape outside the core's domain is a case too: the core's guard must refuse to elaborate (a LEAD below the QK
DIMM's lag).
  check_core.py [--jobs 8]                         the fixed cases (the regression set)
  check_core.py --NSEQ 128 --D 64 [--R 128 --C 64 --BKV 16 --OW 21 --FS 7 --CH 4 --rate 10 --spread 0
                 --seed 11 --out DIR]              one random case at a shape
The workload files: dsp/softmax.v, dsp/dimm.v and dsp/attention.v (hybrid/ has the same attn_core and kernel files;
scripts/check_modules.py)."""
import argparse
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parent
WORK = STUDY / "work" / "tb" / "core_cases"
TMP = STUDY / "work" / "tmp"                 # iverilog's temporary files stay under work/ (as scripts/run.py sets it)
TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(TMP))
# attn_core and the modules it instantiates: the head's file and its folder's softmax.v and dimm.v (2026-11-13)
SRC = [STUDY / "dsp" / f for f in ("softmax.v", "dimm.v", "attention.v")]
PARAMS = ("NSEQ", "D", "BKV", "R", "C", "OW", "FS", "CH")
SIZES = ("SF_DEPTH", "PF_DEPTH", "OF_DEPTH", "LEAD")
DONE_LAT = 4                                 # done after the last O word: the softmax's own done comes 3 after, the core's 1 later
GUARD = "attn_core_parameters_outside_domain"   # the module the core's domain guard instantiates
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import framing  # noqa: E402
import head_ref  # noqa: E402


def hexint(s):
    try:
        return int(s, 16)
    except ValueError:
        return -1                    # an x/z word: never equal to a reference word


def write_rows(d, tag, g, Qm, Km, Vm):
    for nm, M in (("q", Qm), ("k", Km), ("v", Vm)):
        (d / f"{nm}{tag}.hex").write_text("".join(framing.hexline(w, g["Q"] * 8) + "\n" for w in head_ref.row_words(M, g)))


def case(name, p, Qm, Km, Vm, rate=10, spread=0, gaps=0, rpc=0, start_at=0, rows_at=1, reset_after=0, second=None, sizes=None,
         expect=None, out=None, src=None, quiet=False):
    """One case through iverilog. p: the core's parameters (PARAMS); Qm, Km, Vm: NSEQ x D ints in -128..127. rate: cycles
    per row; spread: the row's words in the last of their 8 / NTQ cycles (the hybrid packer's pace at D < I); gaps: idle
    cycles anywhere; start_at, rows_at: the cycles of start and of the first row word after the reset release.
    reset_after > 0: a reset that many cycles after start, then the whole stimulus again on second = (Q2, K2, V2), whose
    O must be exactly what follows (the reset must land in a run: after a softmax start, before done). sizes: LEAD and
    optionally SF_DEPTH, PF_DEPTH, OF_DEPTH, overriding the core's defaults. expect = "starved": the case passes when the
    monitors count a starved softmax read (a test of the monitors; the words are not compared); expect = "domain": it
    passes when the core's guard refuses the elaboration (a shape or a sizing outside its domain). src: the Verilog files
    holding attn_core (default: SRC). Returns the counts and cycles; wrong = 0 is a pass."""
    NSEQ, D, BKV, R, C, OW, FS, CH = (p[k] for k in PARAMS)
    g = head_ref.geometry(NSEQ, D, BKV, R, C)
    RB = g["RB"]
    d = Path(out) if out else WORK / name
    d.mkdir(parents=True, exist_ok=True)
    write_rows(d, "", g, Qm, Km, Vm)
    if reset_after:
        write_rows(d, "2", g, *second)
    pm = dict({k: p[k] for k in PARAMS}, RATE=rate, SPREAD=spread, RPC=rpc)   # rpc: the core's RPC (exp.md D8)
    if sizes:                                # the testbench then sets all four: LEAD here, the depths its own defaults
        if "LEAD" not in sizes or set(sizes) - set(SIZES):
            raise ValueError("sizes: LEAD and any of SF_DEPTH, PF_DEPTH, OF_DEPTH")
        pm.update(OVR=1, **sizes)
    params = [f"-Ptb_attn_core.{k}={v}" for k, v in pm.items()]
    files = [str(f) for f in (src or SRC)]
    plus = [f"+dir={d}", f"+start_at={start_at}", f"+rows_at={rows_at}", f"+gaps={gaps}", f"+reset_after={reset_after}"]
    res = dict(name=name, **{k: p[k] for k in PARAMS}, rate=rate, spread=spread, gaps=gaps, dir=str(d), expect=expect)
    head = f"{name:<22} n {NSEQ:>3} d {D:>2} {R}x{C}"

    def finish(wrong, text, **more):
        res.update(wrong=wrong, line=f"{head} {text}", **more)
        if not quiet:
            print(res["line"], flush=True)
        return res

    (d / "o.out").write_text("")
    with open(d / "iverilog.log", "w") as fh:
        comp = subprocess.run(["iverilog", "-g2012", "-s", "tb_attn_core", "-DSIM", "-o", str(d / "tb.vvp"), *params,
                               str(HERE / "tb_attn_core.v"), str(HERE / "int_sop_4.v"), *files],
                              stdout=fh, stderr=subprocess.STDOUT)
    errs = [ln for ln in (d / "iverilog.log").read_text().splitlines() if "error" in ln.lower()]
    refused = comp.returncode != 0 and any(GUARD in ln for ln in errs) \
        and all(GUARD in ln or "error(s) during elaboration" in ln for ln in errs)      # the guard, and nothing else
    if expect == "domain":
        return finish(0 if refused else 1, "outside the core's domain: " + ("elaboration refused by the guard, as it must be"
                      if refused else "NOT REFUSED (the guard did not stop the elaboration)"), cycles=None, refused=refused)
    if comp.returncode != 0:
        return finish(1, f"FAIL: iverilog exit {comp.returncode}" + (" (the core's domain guard)" if refused else "")
                      + f", {d / 'iverilog.log'}", cycles=None, refused=refused)
    with open(d / "iverilog.log", "a") as fh:
        sim = subprocess.run(["vvp", "-n", str(d / "tb.vvp"), *plus], stdout=fh, stderr=subprocess.STDOUT)
    if sim.returncode != 0:
        return finish(1, f"FAIL: vvp exit {sim.returncode}, {d / 'iverilog.log'}", cycles=None)
    # the event log: the run after the last reset release, and what happened before it
    lines = [ln.split() for ln in (d / "o.out").read_text().splitlines() if ln.strip()]
    ev_all = [ln for ln in lines if ln[0] in ("r", "s", "m", "l", "w", "d", "b")]
    meta = {ln[0]: [int(x) for x in ln[1:]] for ln in lines if ln[0] in ("under", "over", "max", "slack", "param")}
    rel = [i for i, ln in enumerate(ev_all) if ln[0] == "r"]
    pre, ev = ev_all[:rel[-1]], ev_all[rel[-1] + 1:]
    kind = lambda evs, k: [e for e in evs if e[0] == k]                     # noqa: E731
    got_w = [(int(e[1]), hexint(e[2])) for e in kind(ev, "w")]
    s_cyc = [int(e[1]) for e in kind(ev, "s")]
    m_cyc = [int(e[1]) for e in kind(ev, "m")]
    l_cyc = [int(e[1]) for e in kind(ev, "l")]
    d_cyc = [int(e[1]) for e in kind(ev, "d")]
    b_ev = [(int(e[1]), e[2]) for e in kind(ev, "b")]
    # every word, in emission order, against the reference of the data the logged run saw
    ref = head_ref.core(*(second if reset_after else (Qm, Km, Vm)), NSEQ, D, BKV, R, C, FS, OW)
    want = ref["words"]
    got = [w for _, w in got_w]
    bad = sum(a != b for a, b in zip(got, want)) + abs(len(got) - len(want))
    # the protocol: one start, a softmax start per run, done once and DONE_LAT cycles after the last word, busy from the
    # cycle after start through the cycle of done
    s0 = s_cyc[0] if s_cyc else None
    events_ok = bool(got_w) and len(s_cyc) == 1 and len(m_cyc) == RB and len(d_cyc) == 1 \
        and d_cyc[0] == got_w[-1][0] + DONE_LAT and b_ev == [(s0 + 1, "1"), (d_cyc[0] + 1, "0")]
    # the monitors
    under, over = meta.get("under", [-1] * 3), meta.get("over", [-1] * 3)
    monitors = sum(abs(x) for x in under + over)
    # where the reset landed, from the events before it: in a run (a softmax start seen, no done)
    landed = (not reset_after) or (len(kind(pre, "m")) >= 1 and not kind(pre, "d"))
    if expect == "starved":                  # a test of the monitors: the softmax must have been starved and counted
        wrong = 0 if under[0] > 0 or under[2] > 0 else 1
    else:
        wrong = bad + (0 if events_ok else 1) + monitors + (0 if landed else 1)
    cycles = d_cyc[0] - s0 if d_cyc and s_cyc else None
    fmax = dict(zip(("sf", "pf", "of"), meta.get("max", [None] * 3)))
    slack = dict(zip(("sf", "of"), meta.get("slack", [None] * 2)))
    sizes_got = dict(zip(SIZES, meta.get("param", [None] * 4)))
    res.update(words=len(got), bad=bad, cycles=cycles, sm_starts=[m - s0 for m in m_cyc] if s_cyc else [],
               last_row=l_cyc[0] - s0 if l_cyc and s_cyc else None, first_word=got_w[0][0] - s0 if got_w and s_cyc else None,
               fifo_max=fmax, slack=slack, under=under, over=over, events_ok=events_ok, landed=landed,
               pre_reset_words=len(kind(pre, "w")), **sizes_got)
    feed = f"rate {rate:>2}" + (" spread" if spread else "") + (" gaps" if gaps else "") \
        + (f" start@{start_at}" if start_at else "") + (f" rows@{rows_at}" if rows_at != 1 else "")
    if expect == "starved":
        return finish(wrong, f"{feed}: starved on purpose ({len(got)} words, not compared): the monitors counted {under[0]} "
                      f"score reads and {under[2]} o_part reads on an empty FIFO" + (", as they must" if not wrong else
                                                                                     ": NOT COUNTED"))
    note = ""
    if reset_after:
        note = f", reset {'in a run ok' if landed else 'MISSED the run'} ({len(kind(pre, 'm'))} softmax starts before it)"
    flags = ("" if events_ok else ", PROTOCOL") + ("" if not monitors else f", FIFO under {under} over {over}")
    return finish(wrong, f"{feed}: {len(got)} words, {wrong} wrong, {cycles} cycles, softmax at "
                  f"{' '.join(str(x) for x in res['sm_starts'])}, last row {res['last_row']}, fifo max {fmax['sf']}/"
                  f"{fmax['pf']}/{fmax['of']} slack {slack['sf']}/{slack['of']}, lead {sizes_got['LEAD']}{flags}{note}")


def rnd(r, c, rng):
    return [[rng.randint(-128, 127) for _ in range(c)] for _ in range(r)]


def const(r, c, v):
    return [[v] * c for _ in range(r)]


def pick(r, c, rng, values=(-128, 127)):
    return [[rng.choice(values) for _ in range(c)] for _ in range(r)]


def params(NSEQ, D, BKV=16, R=128, C=64, OW=21, FS=7, CH=4):
    return dict(NSEQ=NSEQ, D=D, BKV=BKV, R=R, C=C, OW=OW, FS=FS, CH=CH)


def random_case(name, p, rng, **kw):
    n, d = p["NSEQ"], p["D"]
    Qm, Km, Vm = rnd(n, d, rng), rnd(n, d, rng), rnd(n, d, rng)
    if kw.get("reset_after"):
        kw["second"] = (rnd(n, d, rng), rnd(n, d, rng), rnd(n, d, rng))
    return case(name, p, Qm, Km, Vm, **kw)


def shape_case(NSEQ, D, BKV, R, C, OW, FS, CH, seed=11, out=None, src=None, rate=10, spread=0, gaps=0, rpc=0, **_):
    """One random int8 case at a shape, the parameters as mapping.py gives them (extra keys ignored): cycles (start ->
    done), wrong, sm_starts (each softmax run's start, cycles after start), fifo_max (the FIFOs' largest occupancy)."""
    p = params(NSEQ, D, BKV, R, C, OW, FS, CH)
    return random_case(f"n{NSEQ}d{D}", p, random.Random(seed), rate=rate, spread=spread, gaps=gaps, rpc=rpc,
                       out=out, src=src)


def fixed_cases():
    """The regression set as (function, args, kwargs) triples; each call returns a result dict."""
    bt, jf, jc, dt = params(128, 64), params(32, 32), params(128, 16), params(256, 64)
    R = random.Random
    n, d = bt["NSEQ"], bt["D"]
    lag_jc = 7                                # JetClass: (B - 1)(NTQ - 1) = 7 x 1, the smallest LEAD its guard accepts
    cases = [
        # BERT-Tiny's core: two seeds at the two heads' row paces (10: the hybrid's projections; 8: the DSP head's)
        (random_case, ("bert_tiny_a_r10", bt, R(11)), dict(rate=10)),
        (random_case, ("bert_tiny_a_r8", bt, R(11)), dict(rate=8)),
        (random_case, ("bert_tiny_b_r10", bt, R(13)), dict(rate=10)),
        (random_case, ("bert_tiny_b_r8", bt, R(13)), dict(rate=8)),
        # JetFormer-150P's core (S 32, T 64, B 2, RB 1, TO 16) and JetFormer-JetClass's (D 16: TO 8, rows of 2 words): the
        # hybrid's pace (a row per 10 cycles, the packer's word spacing) and the DSP head's (back to back)
        (random_case, ("jetformer_150p_r10", jf, R(17)), dict(rate=10, spread=1)),
        (random_case, ("jetformer_150p_r4", jf, R(17)), dict(rate=4)),
        (random_case, ("jetclass_r10", jc, R(19)), dict(rate=10, spread=1)),
        (random_case, ("jetclass_r2", jc, R(19)), dict(rate=2)),
    ]
    # DeiT-T's core (RB 4, B 16: the slot memories at 16 blocks), at both heads' paces. The PV DIMM with a copy width
    # of 1 is 105 cycles behind at a run's last block against an o_part slack of 112, so PCW stays 1
    cases += [(random_case, ("deit_t_r10", dt, R(23)), dict(rate=10)),
              (random_case, ("deit_t_r8", dt, R(23)), dict(rate=8))]
    cases += [
        # extremes: Q, K, V all 127 and all -128 (every score saturates at 127), and all three drawn from {-128, 127}
        # (scores at both rails, P at EXP(0) and EXP(-128), the largest o_part sums)
        (case, ("ext_pos", bt, const(n, d, 127), const(n, d, 127), const(n, d, 127)), dict(rate=8)),
        (case, ("ext_neg", bt, const(n, d, -128), const(n, d, -128), const(n, d, -128)), dict(rate=8)),
        (case, ("ext_rails", bt, pick(n, d, R(29)), pick(n, d, R(31)), pick(n, d, R(37))), dict(rate=8)),
        # a reset in the middle of run 0 and one in run 1, each followed by a clean run on new data
        (random_case, ("reset_run0", bt, R(41)), dict(rate=8, reset_after=1500)),
        (random_case, ("reset_run1", bt, R(43)), dict(rate=8, reset_after=2900)),
        # idle cycles anywhere in the row streams (inside the pace the softmax needs)
        (random_case, ("gaps", bt, R(47)), dict(rate=8, gaps=1)),
        (random_case, ("gaps_jetformer", jf, R(53)), dict(rate=10, spread=1, gaps=1)),
        # start against the rows: after every row is in (two blocks of scores wait), in the middle of the rows, and long
        # before the first row
        (random_case, ("start_last", bt, R(59)), dict(rate=8, start_at=1200)),
        (random_case, ("start_mid", jc, R(61)), dict(rate=10, spread=1, start_at=300)),
        (random_case, ("rows_late", jf, R(67)), dict(rate=4, rows_at=700)),
        # the pace the softmax needs, at its edge: JetClass takes a row per 14 cycles (key block 7 just in time) and is
        # starved at 15, which the monitors must count; LEAD at its smallest (the QK DIMM's lag: every score word just in
        # time), and one below it, which the guard must refuse
        (random_case, ("pace_edge", jc, R(71)), dict(rate=14)),
        (random_case, ("pace_starved", jc, R(71)), dict(rate=15, expect="starved")),
        (random_case, ("lead_min", jc, R(73)), dict(rate=10, spread=1, sizes=dict(LEAD=lag_jc))),
        (random_case, ("lead_below", jc, R(73)), dict(rate=10, spread=1, sizes=dict(LEAD=lag_jc - 1), expect="domain")),
    ]
    return cases


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in PARAMS:
        ap.add_argument(f"--{k}", type=int)
    ap.add_argument("--rate", type=int, default=10, help="cycles per row")
    ap.add_argument("--spread", type=int, default=0, choices=(0, 1))
    ap.add_argument("--rpc", type=int, default=0, help="the core's RPC: 10 as the hybrid head sets it")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out")
    ap.add_argument("--jobs", type=int, default=8, help="cases simulated at once")
    a = ap.parse_args(argv)
    if a.NSEQ is not None or a.D is not None:
        if None in (a.NSEQ, a.D):
            ap.error("a shape needs --NSEQ and --D")
        given = {k: getattr(a, k) for k in PARAMS if getattr(a, k) is not None}
        p = {**dict(BKV=16, R=128, C=64, OW=21, FS=7, CH=4), **given}
        r = shape_case(**p, seed=a.seed, out=a.out, rate=a.rate, spread=a.spread, rpc=a.rpc)
        print("PASS" if not r["wrong"] else f"FAIL: {r['wrong']}")
        return 1 if r["wrong"] else 0
    todo = fixed_cases()
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as pool:
        futs = [pool.submit(fn, *args, **dict(kw, quiet=True)) for fn, args, kw in todo]
        results = []
        for fu in futs:                       # in case order, each line as soon as its case and those before it are done
            results.append(fu.result())
            print(results[-1]["line"], flush=True)
    tag = lambda r: r["name"]                                               # noqa: E731
    failed = [tag(r) for r in results if r["wrong"]]
    outside = [tag(r) for r in results if r["expect"] == "domain" and not r["wrong"]]
    note = f"; {len(outside)} of them shapes or sizings the core's guard refuses, as it must: {', '.join(outside)}" if outside else ""
    print(f"ALL PASS ({len(results)} cases{note})" if not failed else
          f"FAIL: {len(failed)} of {len(results)} cases: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
