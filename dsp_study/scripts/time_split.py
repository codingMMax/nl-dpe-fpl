#!/usr/bin/env python3
"""time_split.py: where the time of one inference goes (exp.md section 4, D32).
For each head, crossbar, d_model and n of the sweep, the cycles in three parts:
  fill   the start to the start of the first QK^T job (the projections that come before it)
  core   that job to the end of the head without the output projection (QK^T, softmax, PV)
  drain  that end to the last word of the output projection
Fill + core + drain = the cycles of the point (results/attention_sweep.csv). The core rate is n^2 / core, the scores
of the head for each clock cycle of the core.
Hybrid and DSP-only: scripts/dsp_cycles.py (t_q, the cycles of the head, the cycles). DPE-based: the legacy simulator
gives the first job of the QK^T DIMM and the end of the head; the record of the point (work/runs/dpe/<RxC>/...) gives
the cycles. The end of the head must equal head_cycles of the record. The 180 DPE-based runs take about 20 minutes
on one process.

  python3 dsp_study/scripts/time_split.py [--jobs 12] [--csv dsp_study/results/time_split.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent             # dsp_study/scripts/
STUDY = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import dsp_cycles  # noqa: E402
import head_sweep as hs  # noqa: E402

CSV = STUDY / "results" / "time_split.csv"
COLS = ["head", "dpe_size", "d_model", "n", "fill", "core", "drain", "cycles", "scores_per_cycle"]


def split(n: int, fill: int, head: int, total: int) -> dict:
    """The three parts from the cycle of the first QK^T job (fill), the end of the head (head) and the last word of the
    output projection (total). Each part must be above 0."""
    vals = (n, fill, head, total)
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
        raise ValueError(f"cycles must be integers: {vals}")
    if not (n > 0 and 0 < fill < head < total):
        raise ValueError(f"no split from n {n}, fill {fill}, head {head}, total {total}: need 0 < fill < head < total")
    core = head - fill
    return dict(fill=fill, core=core, drain=total - head, cycles=total, scores_per_cycle=n * n / core)


def model_split(head: str, size: str, n: int, dm: int) -> dict:
    """Hybrid and DSP-only: the counters of the cycle model. The first job starts at t_q (dsp_cycles._sequence: the
    first K block is in before the first Q tile, S >= B_kv)."""
    R, C = (int(x) for x in (hs.REF_TILING if head == hs.DSP else size).split("x"))
    m = dsp_cycles.cycles_o("dsp" if head == hs.DSP else "hybrid", n, dm, hs.D, R, C)
    return split(n, m["t_q"], m["head_cycles"], m["cycles"])


def dpe_records(runs: Path = hs.RUNS) -> dict:
    """(crossbar, n, d_model) -> the cycles and head_cycles of the record of the legacy simulator."""
    out = {}
    for size in hs.SIZES:
        for f in sorted((runs / "dpe" / size).glob("attention_o_*/result.json")):
            r = json.loads(f.read_text())
            sh, sim = (r.get("shape") or {}).get("shape") or {}, r.get("sim") or {}
            if sh.get("d") == hs.D and sim.get("ok") and sim.get("cycles"):
                out[(size, sh["n"], sh["d_model"])] = dict(cycles=sim["cycles"], head_cycles=sim["head_cycles"])
    return out


def dpe_run(key: tuple) -> tuple:
    """One DPE-based point in the legacy simulator: (key, first QK^T job, end of the head, seconds)."""
    import mapping  # noqa: F401  (puts sim/ on the path)
    from legacy.core.engine import run
    from legacy.models.attentionHead import attentionHead, headParams
    size, n, dm = key
    R, C = (int(x) for x in size.split("x"))
    t0 = time.time()
    g, parts = attentionHead(headParams(n, dm, hs.D, R, C, P_PROJ=1), withValues=False)
    rep = run(g)
    ctrl = parts["ctrl"]
    first = min(s.tStart for s in rep.steps["qk"] if s.process == "jobs")
    return key, int(first - ctrl.tStart), int(ctrl.done - ctrl.tStart), time.time() - t0


def rows_all(jobs: int, log=print) -> list:
    rec = dpe_records()
    keys = [(s, n, dm) for s in hs.SIZES for dm in hs.DMODEL for n in hs.SEQ]
    missing = [k for k in keys if k not in rec]
    if missing:
        raise SystemExit(f"no record of the legacy simulator for {missing}")
    keys.sort(key=lambda k: -k[1])                  # the longest runs first
    got = {}
    with mp.Pool(jobs) as pool:
        for i, (key, first, head, sec) in enumerate(pool.imap_unordered(dpe_run, keys), 1):
            if head != rec[key]["head_cycles"]:
                raise SystemExit(f"{key}: the simulator ends the head at {head}, the record at {rec[key]['head_cycles']}")
            got[key] = split(key[1], first, head, rec[key]["cycles"])
            log(f"  [{i}/{len(keys)}] DPE-based {key[0]} d_model {key[2]} n {key[1]}: {sec:.1f} s")
    rows = []
    for dm in hs.DMODEL:
        for n in hs.SEQ:
            for head, size in hs.SERIES:
                p = got[(size, n, dm)] if head == hs.DPE else model_split(head, size, n, dm)
                rows.append(dict(head=head, dpe_size=size, d_model=dm, n=n, **p))
    return rows


def check(rows: list, sweep: list) -> None:
    """Each point must have the cycles of results/attention_sweep.csv."""
    want = {(r["head"], r["dpe_size"], r["d_model"], r["n"]): r["cycles"] for r in sweep}
    bad = [(k, r["cycles"], want.get(k)) for r in rows
           for k in [(r["head"], r["dpe_size"], r["d_model"], r["n"])] if want.get(k) != r["cycles"]]
    if bad or len(rows) != len(want):
        raise SystemExit(f"the split does not match the sweep: {bad[:5]} ({len(rows)} rows, {len(want)} in the sweep)")


def write(rows: list, path: Path) -> None:
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLS)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: f"{r[k]:.4f}" if k == "scores_per_cycle" else r[k] for k in COLS})


def read(path: Path = CSV) -> dict:
    """(head, crossbar, d_model, n) -> fill, core, drain, cycles, scores_per_cycle. Each row must add up."""
    out = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            key = (r["head"], r["dpe_size"], int(r["d_model"]), int(r["n"]))
            if key in out:
                raise ValueError(f"{path}: two rows for {key}")
            fill, core, drain, total = (int(r[k]) for k in ("fill", "core", "drain", "cycles"))
            p = split(key[3], fill, fill + core, total)
            if p["drain"] != drain:
                raise ValueError(f"{path}: {key}: fill + core + drain is not the cycles")
            out[key] = p
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--csv", default=str(CSV))
    a = ap.parse_args(argv)
    if a.jobs < 1:
        raise SystemExit("--jobs must be 1 or more")
    t0 = time.time()
    rows = rows_all(a.jobs, log=lambda s: print(s, flush=True))
    check(rows, hs.load())
    write(rows, Path(a.csv))
    print(f"\n{'head':<10}{'crossbar':<9}{'n':>6}{'fill':>9}{'core':>10}{'drain':>8}{'scores/cycle':>14}   (d_model 128)")
    for r in rows:
        if r["d_model"] == hs.DMODEL[0] and r["n"] in (hs.SEQ[0], hs.SEQ[-1]):
            print(f"{r['head']:<10}{r['dpe_size']:<9}{r['n']:>6}{r['fill']:>9,}{r['core']:>10,}{r['drain']:>8,}"
                  f"{r['scores_per_cycle']:>14.2f}")
    print(f"csv: {a.csv} ({len(rows)} rows, each equal to the sweep's cycles); {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
