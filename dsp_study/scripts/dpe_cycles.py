#!/usr/bin/env python3
"""dpe_cycles.py — the DPE side's cycles, from the legacy simulator's cycle-exact models (sim/legacy; the user's decision
of 2026-11-09: the DPE-based variants are not run in iverilog).
  dimm       one job of a DIMM instance: its go -> done (the operands loaded first; that time is not the GEMM's), and
             the go-to-go period of three queued jobs
  softmax    softmax_online_top + acc wired as the head wires them (la, ll), the scores and o_part always ready, as the
             DSP testbench feeds its module: the start -> the accumulator's run_done
  proj       one projection: the head's n token rows back to back through gemm_top (one pass per row): the run's
             cycles, first plane in -> last plane out
  attention  the head as stage 1 priced it (sim/legacy/platform/rows.py attentionRow): the controller's start -> done
Usage: dpe_cycles.py dimm_qk bert_tiny | dpe_cycles.py softmax 64x128x64 | dpe_cycles.py proj bert_tiny |
       dpe_cycles.py attention bert_tiny
       [--dpe 128x64]"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent             # dsp_study/scripts/
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import mapping  # noqa: E402  (puts sim/, rtl/ and dse/ on the path)
from legacy.core.engine import run  # noqa: E402
from legacy.core.environment import Sink, Source  # noqa: E402
from legacy.core.graph import Graph  # noqa: E402
from legacy.models.attentionHead import attentionHead, headParams  # noqa: E402
from legacy.models.gemm import GemmParams, GemmTop  # noqa: E402
from legacy.models.softmaxAccumulator import SoftmaxAccParams, SoftmaxOnlineAcc  # noqa: E402
from legacy.models.softmaxOnline import SoftmaxOnline, SoftmaxOnlineParams  # noqa: E402
from tb.dimm.cases import build as dimmBuild, convPeriod, randomCase  # noqa: E402

DIMM_KEYS = ("M", "N", "K", "R", "C", "N_E", "A_DOM", "A_SIGNED", "A_CH", "A_SLOTS", "A_FRAME", "A_ROWS", "B_DOM",
             "B_SIGNED", "B_CH", "B_SLOTS", "TRANS_B", "NARROW", "C_CAP")


def dimm(p: dict, jobs: int = 3) -> dict:
    """p: the DIMM's parameters (mapping.py; the wrapper's credit keys are dropped)."""
    q = {k: p[k] for k in DIMM_KEYS}
    rng = np.random.default_rng(1)
    out = dict(jobs=jobs)
    for n in (1, jobs):
        case = randomCase(f"dimm_{n}", q, 1, n, [(0, b, 0) for b in range(n)], rng, aPeriod=convPeriod(),
                          bPeriod=convPeriod())
        g, tile, sink = dimmBuild(case, withValues=False)
        rep = run(g)
        steps = sorted((s for s in rep.steps["dimm"] if s.process == "jobs"), key=lambda s: s.tStart)
        if n == 1:
            out.update(go=steps[0].tStart, done=steps[0].tDone, cycles=steps[0].tDone - steps[0].tStart,
                       total=rep.cycles, waves=len(steps[0].events.get("waves", [])))
        else:
            out["back_to_back"] = steps[1].tStart - steps[0].tStart
    return out


def softmax(p: dict) -> dict:
    """p: the softmax + accumulator parameters (mapping.py)."""
    S, N, D = p["S"], p["N"], p["D"]
    smp = SoftmaxOnlineParams(S=S, BKV=p["BKV"], N=N, R=p["R"], C=p["C"], P=p["P"], N_EXP=p["N_EXP"], S_CH=p["S_CH"],
                              LP_CAP=2, LA_CAP=2, LL_CAP=1)
    accp = SoftmaxAccParams(S=S, D=D, R=p["R"], C=p["C"], P=p["P"], N_OC=p["N_OC"], NBLK=N // p["BKV"], SO=p["SO"],
                            LN=p["LN"], P_CH=p["P_CH"], VWP=p["VWP"])
    sm = SoftmaxOnline("sm", smp, runs=1, withValues=False)
    acc = SoftmaxOnlineAcc("acc", accp, runs=1, withValues=False)
    d, ad, sp, ap = sm.d, acc.d, sm.ports(), acc.ports()
    B = d.B
    src = Source("s_src", replace(sp["s"], direction="out"), B, d.NWB, availableAt=0, withValues=False)
    go = Source("go_src", replace(sp["go"], direction="out"), 1, 1, availableAt=0, withValues=False)
    lp = Sink("lp_snk", replace(sp["lp"], direction="in"), B, d.NWB, creditLatency=1, withValues=False)
    psrc = Source("p_src", replace(ap["p"], direction="out"), B, ad.P_OC, availableAt=0, withValues=False)
    osnk = Sink("o_snk", replace(ap["o"], direction="in"), 1, ad.W, withValues=False)
    g = Graph(f"softmax_S{S}N{N}D{D}", [src, go, sm, lp, psrc, acc, osnk],
              [("s_src.s", "sm.s"), ("go_src.go", "sm.go"), ("sm.lp", "lp_snk.lp"), ("sm.la", "acc.la"),
               ("sm.ll", "acc.ll"), ("p_src.p", "acc.p"), ("acc.o", "o_snk.o")])
    rep = run(g)
    smDone = [s.events["done"] for s in rep.steps["sm"] if "done" in s.events]
    return dict(cycles=int(acc.runDoneAt[0]), total=rep.cycles, softmax_done=smDone[0] if smDone else None,
                o_last=max(w.time for w in osnk.received), blocks=B, N_OC=p["N_OC"], P_CH=p["P_CH"])


def proj(p: dict, rows: int) -> dict:
    """p: gemm_top's parameters (mapping.py); rows: the token rows, one pass each, back to back."""
    gp = GemmParams(**{k: p[k] for k in ("K", "N", "R", "C", "P", "ROWS_USED", "COLS_USED")})
    gemm = GemmTop("gemm", gp, rows=rows, withValues=False)
    ports = gemm.ports()
    src = Source("x", replace(ports["act"], direction="out"), rows, gemm.d.V, availableAt=0, withValues=False)
    snk = Sink("y", replace(ports["out"], direction="in"), rows, gemm.d.H, withValues=False)
    rep = run(Graph(f"proj_K{gp.K}N{gp.N}", [src, gemm, snk], [("x.act", "gemm.act"), ("gemm.out", "y.out")]))
    return dict(cycles=int(rep.cycles), rows=rows, tiles=gemm.d.NTILES, o_last=max(w.time for w in snk.received))


def attention(name: str, R: int, C: int) -> dict:
    """The head at the fixed mapping: the controller's start -> done, as the stage-1 rows took it."""
    h = mapping.HEADS[name]
    hp = headParams(h["n"], h["d_model"], h["d"], R, C, P_PROJ=1)
    g, parts = attentionHead(hp, withValues=False)
    rep = run(g)
    ctrl = parts["ctrl"]
    return dict(cycles=int(ctrl.done - ctrl.tStart), start=int(ctrl.tStart), done=int(ctrl.done), total=rep.cycles,
                crossbars=rep.totalResources.nCrossbars, passes=rep.totalCounts.nPasses)


def o_schedule(arrive: list, RPW: int, NWV: int, RLW: int) -> list:
    """o_planes (dpe/attention.v): arrive[w] = the cycle of the first plane word of wave w. Returns the cycle of the
    first plane word of each row at the GEMM's input. A word is at the FIFO's output two cycles after its cycle, a
    wave loads in 8 cycles, and a row takes 10 cycles. tb/check_dpe_oproj.py checks this schedule against the RTL."""
    rows, free = [], 0
    for w, t in enumerate(arrive):
        c = free
        for b in range(8):
            c = max(c, t + b + 2) + 1
        n = RLW if w % NWV == NWV - 1 else RPW
        rows += [c + 10 * r for r in range(n)]
        free = c + 10 * n
    return rows


def attention_o(name: str, R: int, C: int) -> dict:
    """The head with the output projection (dpe_attention_o): the legacy simulator gives the cycle of each output wave
    of att_head (its first plane word; the head's done is 9 cycles after the last one). o_planes then gives one row to
    gemm_top in each 10 cycles; a row's last plane word leaves gemm_top 18 cycles after its first plane word goes in
    (11 to the first output plane at one row tile, then 8 planes). done comes one cycle after the last Y word."""
    h = mapping.HEADS[name]
    hp = headParams(h["n"], h["d_model"], h["d"], R, C, P_PROJ=1)
    g, parts = attentionHead(hp, withValues=False)
    rep = run(g)
    ctrl = parts["ctrl"]
    arrive = [int(w.time - ctrl.tStart) for w in parts["sink"].received]
    I, D, S, N_OC = hp.I, hp.D, hp.S, hp.N_OC
    poc = S * D // I
    nwv = -(-poc // N_OC)
    rows = o_schedule(arrive, N_OC * I // D, nwv, (poc - (nwv - 1) * N_OC) * I // D)
    last_y = rows[-1] + 18
    return dict(cycles=last_y + 1, head_cycles=int(ctrl.done - ctrl.tStart), o_last_word=last_y, waves=len(arrive),
                rows=len(rows), crossbars=rep.totalResources.nCrossbars + -(-hp.DM // C))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("block")
    ap.add_argument("shape")
    ap.add_argument("--dpe", default="128x64")
    a = ap.parse_args(argv)
    R, C = mapping.parse_dpe(a.dpe)
    blk = mapping.resolve(a.block, a.shape, R, C)
    p = blk["variants"]["dpe"]["params"]
    if a.block.startswith("dimm"):
        r = dimm(p)
    elif a.block == "softmax":
        r = softmax(p)
    elif a.block == "proj":
        r = proj(p, blk["shape"]["n"])
    elif a.block == "attention_o":
        r = attention_o(blk["size"], R, C)
    else:
        r = attention(blk["size"], R, C)
    print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
