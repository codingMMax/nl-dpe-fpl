#!/usr/bin/env python3
"""dsp_cycles.py — the cycles of the Hybrid and DSP-only heads with no simulation (exp.md section 4).

The two heads have no wait that depends on the data. Thus start -> done is a function of the parameters.
The model steps the counters of attn_core cycle by cycle. Each term is a counter of the RTL. No term is a fit.
- Rows: the cycle at which each row of Q, K and V is in the core. It comes from the projection of the head.
- QK jobs: a job starts when the job before it ends and its rows are in. Its scores arrive one in each cycle.
- Softmax: a run starts when the softmax is idle and the FIFO has the lead of scores. Its length is fixed.
`starved` counts the scores that the softmax reads before they arrive. It must be 0.

  dsp_cycles.py hybrid|dsp <head name | n x d_model x d> [--dpe 128x64]
  dsp_cycles.py check     compares the model with each simulated head and core case; exit 1 on a difference
  dsp_cycles.py sweep     the model at the 15 shapes of the first sweep, for the two heads and the two crossbar sizes
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent             # dsp_study/scripts/
STUDY = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import mapping  # noqa: E402

CH = 4                                             # DSPs per chain (the heads' default)


def _clog2(x: int) -> int:
    return (x - 1).bit_length()


def _sequence(z: dict, RB: int, S: int, row_in, run_more: int = 0, lat_more: int = 0) -> dict:
    """attn_core's sequencer, a cycle at a time, counters only. z: mapping.core_sizes; row_in(r): the cycle row r's
    last word is in the core. run_more, lat_more: more cycles in a softmax run and in the QK DIMM than the heads of
    dsp/ and hybrid/ have (the full-precision heads, exp.md D40; default 0). Returns the softmax starts, the
    cycles, `starved` (score words read before they arrived: must be 0) and `slack` (the fewest cycles a score word had
    been ready when the softmax took it, as the testbench counts it)."""
    B, NTQ, T = z["B"], z["NTQ"], z["T"]
    run = (B + 3) * T + S + 12 + run_more           # dsp_softmax: B + 2 slots, S + 1 of lq, the passes, a slot of O, 6
    t_a = [row_in(S * (a + 1) - 1) for a in range(RB)]                     # Q tile a in
    t_k = [row_in(z["BKV"] * (b + 1) - 1) for b in range(B)]               # K block b in
    nj, lat = RB * B, NTQ + CH + 6 + lat_more
    taken = started = popped = starved = 0
    end_prev, jobs, starts = 0, [], []              # jobs: the first-arrival cycle of each started job's words
    ready = deque()                                 # the arrival cycle of every score word in the FIFO
    slack = None
    sm_idle_at, r, t = 0, 0, 0
    while r < RB or t < starts[-1] + run:
        # the softmax reads a word a cycle for B slots from the cycle after its start
        if starts and starts[-1] < t <= starts[-1] + B * T:
            if ready:
                w = t - ready.popleft() - 1
                slack = w if slack is None else min(slack, w)
            else:
                starved += 1
            popped += 1
        # the words of the jobs in flight
        for f in jobs:
            if f <= t < f + T:
                ready.append(t)
        jobs = [f for f in jobs if t < f + T]
        # the jobs: taken when the DIMM has no job queued and the FIFO has a block of room that no job holds; started
        # when the job before it ends and its Q tile and K block are in
        if taken < nj and taken == started and T * taken - popped <= z["SFD"] - T:
            taken += 1
        if started < taken and t >= end_prev and t >= t_a[started // B] and t >= t_k[started % B]:
            jobs.append(t + lat)
            end_prev = t + T + NTQ - 1
            started += 1
        # the runs: the softmax idle and the lead in the FIFO
        if r < RB and t >= sm_idle_at and len(ready) >= (z["LEAD0"] if r == 0 else z["LEAD"]):
            starts.append(t + 1)
            sm_idle_at = t + run                    # the next run can start the cycle after this run's done
            r += 1
        t += 1
    return dict(T=T, B=B, RB=RB, lead=z["LEAD"], lead0=z["LEAD0"], sf_depth=z["SFD"], pv_cpw=z["PCW"], t_q=t_a[0],
                run=run, softmax_starts=starts, cycles=starts[-1] + run, starved=starved, slack=slack,
                back_to_back=RB * run + starts[0])


def cycles(variant: str, n: int, dm: int, d: int, R: int, C: int, run_more: int = 0, lat_more: int = 0) -> dict:
    """start -> done of one head, with the softmax starts; ValueError outside the core's domain. run_more, lat_more:
    as in _sequence."""
    if variant not in ("hybrid", "dsp"):
        raise ValueError("the model covers the hybrid and DSP-based heads; the DPE-based head is dpe_cycles.py")
    I = min(R, C)
    S, Q = min(n, I), I // 8
    bad = mapping.core_guard(variant, n, d, Q, S, CH)
    if bad:
        raise ValueError(f"({n}, {dm}, {d}) at {R}x{C} is outside attn_core's domain: " + "; ".join(bad))
    z = mapping.core_sizes(variant, n, d, Q, S, CH)
    NTQ = z["NTQ"]
    if variant == "hybrid":
        V = -(-dm // R)                             # row tiles of one projection
        l_w = (_clog2(V) if V > 1 else 0) + 1       # gemm_top: TREE_PIPE + SER_LAT
        # the token planes of row r start when the three gemm_top are ready (a row in 10 cycles); gemm_top, xpose and
        # pack give the row's last word 27 + L_W cycles later (+1 for the packer at d < I). Fitted to the simulation
        # of 2026-11-16 (n 32, d_model 64, d 32): 10 cycles fewer than the head before it, which had a transposer at
        # the input.
        row0, step = 28 + l_w + (1 if d < I else 0), 10
        parts = dict(l_w=l_w)
    else:
        nc = dm // 4 // CH                          # chains per lane
        tl = _clog2(nc) if nc > 1 else 0            # levels of the registered adder tree
        vl = CH + 4 + (tl - 1 if tl > 1 else 0)     # dsp_gemm's VL
        gemm = NTQ * (n + Q + CH - 2) + vl - 2      # proj start -> the GEMM's done: NT = D / TN = NTQ column tiles, each
                                                    # TN = Q cycles of column fetch, n rows, CH - 2 of drain (dsp_gemm)
        row0, step = 8 * n + 1 + gemm + 2 + NTQ - 1, NTQ    # 8 token words a row, the GEMM, NTQ words a row out
        parts = dict(proj_start=8 * n + 1, gemm=gemm)
    m = _sequence(z, n // S, S, lambda r: row0 + step * r, run_more, lat_more)
    return dict(variant=variant, n=n, d_model=dm, d=d, dpe=f"{R}x{C}", S=S, **m, **parts)


def cycles_o(variant: str, n: int, dm: int, d: int, R: int, C: int, run_more: int = 0, lat_more: int = 0,
             o_vpd: int = 4) -> dict:
    """start -> done of a head with the output projection (hybrid_attention_o, dsp_attention_o).
    The O words of softmax run r leave the head in T cycles that end 4 cycles before the end of the run. o_rows gives
    the first word 3 cycles after the first O word. Hybrid: xpose and gemm_top take a row in 10 cycles, and a row is
    28 cycles from its first word in to its last plane word out (simulations of 2026-11-16 at 128x64 and 512x128). DSP-only: one pass for each softmax run: S 8 load words, the GEMM,
    then the S rows out; the next pass loads after the done of the pass before. run_more, lat_more: as in _sequence.
    o_vpd: the values on one DSP of the DSP-only output projection (4; 2 with O of 16 bits, exp.md D40)."""
    m = cycles(variant, n, dm, d, R, C, run_more, lat_more)
    S, T, run = m["S"], m["T"], m["run"]
    Q = min(R, C) // 8
    NTQ = d // Q
    burst = [s + run - 3 - T for s in m["softmax_starts"]]          # the cycle of the first O word of each run
    free = 0                                                        # the cycle the projection can take a new row
    if variant == "hybrid":
        for b in burst:
            last_row_in = max(b + 3, free) + 10 * (S - 1)           # the first word of the run's last row
            free = last_row_in + 10
        last_y = last_row_in + 28
        parts = dict()
    else:
        nc = d // o_vpd // CH                                       # chains in one lane: the inner dimension is d
        tl = _clog2(nc) if nc > 1 else 0
        vl = CH + 4 + (tl - 1 if tl > 1 else 0)
        ni = dm // 3 if dm % 3 == 0 else dm                         # columns of one instance
        tno = Q * ni // d                                           # lanes of one instance
        gemm = NTQ * (tno + S + CH - 2) + vl - 2
        for b in burst:
            p_start = max(b + 3, free) + S * 8                      # the cycle after the last load word
            last_y = p_start + gemm + 2 + S * NTQ - 1
            free = last_y + 2                                       # done the cycle after the last word; then loading
        parts = dict(o_gemm=gemm, o_instances=dm // ni, o_lanes=tno)
    return dict(m, head_cycles=m["cycles"], cycles=last_y + 1, o_last_word=last_y, **parts)


def core_cycles(n: int, d: int, R: int, C: int, rate: int, rpc: int = 0, spread: int = 0, run_more: int = 0,
                lat_more: int = 0) -> dict:
    """start -> done of attn_core alone as tb/check_core.py drives it: a row of Q, K and V per `rate` cycles from the
    cycle after start (row r in at rate r + NTQ; its words over 8 cycles with `spread`), the core's RPC = rpc.
    run_more, lat_more: as in _sequence."""
    I = min(R, C)
    S, Q = min(n, I), I // 8
    bad = mapping.core_guard("dsp", n, d, Q, S, CH, rpc)
    if bad:
        raise ValueError(f"the core at n {n}, d {d}, {R}x{C} is outside its domain: " + "; ".join(bad))
    z = mapping.core_sizes("dsp", n, d, Q, S, CH, rpc)
    row0 = 8 if spread else z["NTQ"]
    m = _sequence(z, n // S, S, lambda r: row0 + rate * r, run_more, lat_more)
    return dict(n=n, d=d, dpe=f"{R}x{C}", S=S, rate=rate, rpc=rpc, **m)


def sweep() -> int:
    """The model at the 15 shapes of the first sweep: both heads, both crossbar sizes."""
    print(f"{'dpe':<8} {'variant':<7} {'shape':<16} {'cycles':>10} {'vs back to back':>16} {'lead0':>6} {'FIFO':>5} "
          f"{'PV copy':>7} {'starved':>7}")
    bad = 0
    for R, C in ((128, 64), (512, 128)):
        for v in ("hybrid", "dsp"):
            for name in mapping.shapes_arg("sweep"):
                h = mapping.HEADS[name]
                m = cycles(v, h["n"], h["d_model"], h["d"], R, C)
                bad += m["starved"] > 0
                print(f"{m['dpe']:<8} {v:<7} {'(%d, %d, %d)' % (m['n'], m['d_model'], m['d']):<16} {m['cycles']:>10,} "
                      f"{100.0 * (m['cycles'] / m['back_to_back'] - 1):>+15.1f}% {m['lead0']:>6} {m['sf_depth']:>5} "
                      f"{m['pv_cpw']:>7} {m['starved']:>7}")
    return 1 if bad else 0


# a core case line of tb/check_core.py; the lines of the cases run before 2026-11-16 have "NL 0" (the DSP softmax, the
# softmax of today) or "NL 1" (the ACAM crossbars, removed), and only the first ones match
CORE_LINE = re.compile(r"^(\S+)\s+(?:NL 0 )?n\s*(\d+) d\s*(\d+) (\d+)x(\d+) rate\s*(\d+)( spread)?: \d+ words, 0 wrong, "
                       r"(\d+) cycles, softmax at ([\d ]+), last row \d+, fifo max (\d+)/\d+/\d+ slack (\d+)/\d+, lead \d+")
PLAIN = re.compile(r"(_r\d+|^n\d+d\d+)$")        # the cases with a steady row stream from the cycle after start
CORE_RPC = {}                                     # the logs of the cases run with --rpc 10 (log stem: 10); none today


def check() -> int:
    """The model against every simulated hybrid and DSP-based head under work/runs/, and against the core cases
    (tb/check_core.py) whose lines are in work/tmp/d8_*.log."""
    rows, wrong = 0, 0
    print(f"{'variant':<7} {'dpe':<8} {'shape':<16} {'simulated':>10} {'model':>10} {'diff':>6}  softmax starts")
    for f in sorted((STUDY / "work" / "runs").glob("*/*/attention_*/result.json")):
        s = (json.loads(f.read_text()).get("sim") or {})
        if s.get("variant") not in ("hybrid", "dsp") or not s.get("cycles"):
            continue
        m = cycles(s["variant"], s["NSEQ"], s["DM"], s["D"], s["R"], s["C"])
        starts = m["softmax_starts"] == s.get("softmax_starts")
        diff = m["cycles"] - s["cycles"]
        rows += 1
        wrong += (diff != 0) or not starts
        print(f"{s['variant']:<7} {m['dpe']:<8} {'(%d, %d, %d)' % (s['NSEQ'], s['DM'], s['D']):<16} {s['cycles']:>10,} "
              f"{m['cycles']:>10,} {diff:>+6}  {'equal' if starts else 'DIFFERENT'}")
    print(f"{rows} simulated heads, {wrong} different from the model")
    crow, cwrong = 0, 0
    print(f"\n{'core case':<22} {'n':>5} {'d':>3} {'rate':>4} {'simulated':>10} {'model':>10} {'diff':>6}  "
          f"{'starts':<9} {'slack sim/model':>15}  FIFO sim/model")
    for log in sorted((STUDY / "work" / "tmp").glob("d8_*.log")):
        for line in log.read_text().splitlines():
            g = CORE_LINE.match(line)
            if not g or not PLAIN.search(g.group(1)):
                continue
            name, n, d, R, C, rate = g.group(1), *map(int, g.group(2, 3, 4, 5, 6))
            m = core_cycles(n, d, R, C, rate, CORE_RPC.get(log.stem, 0), 1 if g.group(7) else 0)
            sim_c, sim_s = int(g.group(8)), [int(x) for x in g.group(9).split()]
            ok = m["cycles"] == sim_c and m["softmax_starts"] == sim_s and m["slack"] == int(g.group(11))
            crow += 1
            cwrong += not ok
            print(f"{name:<22} {n:>5} {d:>3} {rate:>4} {sim_c:>10,} {m['cycles']:>10,} {m['cycles'] - sim_c:>+6}  "
                  f"{'equal' if m['softmax_starts'] == sim_s else 'DIFFERENT':<9} {g.group(11) + ' / ' + str(m['slack']):>15}  "
                  f"{g.group(10)} / {m['sf_depth']}")
    print(f"{crow} simulated core cases, {cwrong} different from the model (cycles, softmax starts, score slack)")
    return 1 if wrong or cwrong or not rows else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("variant", choices=("hybrid", "dsp", "check", "sweep"))
    ap.add_argument("shape", nargs="?")
    ap.add_argument("--dpe", default="128x64")
    a = ap.parse_args(argv)
    if a.variant == "check":
        return check()
    if a.variant == "sweep":
        return sweep()
    if not a.shape:
        ap.error("a shape: a head name or <n>x<d_model>x<d>")
    R, C = mapping.parse_dpe(a.dpe)
    name = mapping.head_name(a.shape)
    if name not in mapping.HEADS:
        ap.error(f"no head {a.shape!r}")
    h = mapping.HEADS[name]
    print(json.dumps(cycles(a.variant, h["n"], h["d_model"], h["d"], R, C)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
