#!/usr/bin/env python3
"""run_flex.py — the VTR runs of DSE stage 2's flexibility side (dse/stage2/PLAN.md "VTR runs", steps 2 and 3), on
stage 1's tools, memory gate and worker pool (dse/vtr/vtr_dse.py).

  size    step 2. Synthesize each benchmark once on original.xml (run_vtr_flow.py ending after ABC), pack it there
          (VPR --pack with a run's own options) for its size, then run the benchmark with the most CLBs through VPR
          once on original.xml with the first seed: the first of step 3's runs, timed. Writes benchmark_sizes.csv and
          run_cost.md.
  gate    step 2's gate to step 3 (PLAN.md): prints each criterion with what was found; exit 0 if all hold.
  sweep   step 3. Every (file, benchmark, seed) with no result yet, seed by seed: VPR on the benchmark's netlist. A
          run with a result (ok, no_fit, unroutable) is never repeated; one that was cut or ended in error is. It
          takes no new run after MAX_ERRORS errors, or once VPR's blocks for a file differ from fpga_table.csv. Writes
          flex_runs.csv and flexscore.csv as the runs end.
  tables  the tables again from the run folders; no tool runs.
  --self-test   the log parser, the statuses, FlexScore, the cost estimate and the gate by hand; then size, gate and
                sweep on fake tools: the command lines, a resume, a cut run, the three failures, the two stops.

Folders: work/stage2/netlists/<benchmark>/ (synth.log; synth/ = run_vtr_flow's folder with <benchmark>.abc.blif;
pack/), work/stage2/flex/<file>/<benchmark>/s<seed>/ (vpr.out = VPR under `time -v`, flow.log = the result line,
vpr_stdout.log), work/stage2/run_flex.log (one timestamped line per event), run_flex.pid. Paths handed to the tools
are absolute.
Usage: python3 dse/stage2/run_flex.py size|gate|sweep|tables [--jobs N] [--free-gib G] [--mem-gib G]
       python3 dse/stage2/run_flex.py --self-test
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dse" / "vtr"))            # stage 1's VTR flow: smoke.py, run_vtr.py, vtr_dse.py
import smoke  # noqa: E402
import vtr_dse as D  # noqa: E402
from run_vtr import build_vtr_command  # noqa: E402
from dse.stage2 import gen_arch  # noqa: E402
from dse.stage2.space import BENCHMARKS, CLB_ESTIMATE, DSP_BENCHMARK  # noqa: E402

ORIGINAL = gen_arch.ORIGINAL
SEEDS, WIDTH, SDC = D.SEEDS, smoke.ROUTE_CHAN_WIDTH, smoke.SDC           # stage 1's: 11/13/17, 300, every clock at 0
BENCH_DIR = smoke.VTR_ROOT / "vtr_flow" / "benchmarks" / "verilog"
NEED = ("clb", "dsp", "mem", "io")                                       # what a benchmark takes, as the table names it
VPR_TILE = {"clb": "clb", "dsp": "dsp_top", "mem": "memory", "io": "io", "dpe_tiles": "wc"}   # table column -> VPR block
GATE_HOURS = 72                 # the gate's limit on step 3's estimated wall time
MAX_ERRORS = 3                  # the sweep takes no new run after this many runs ended in error
DISK_GB_PER_RUN = 1.5           # a run's folder: the packed netlist twice, the routing, the reports
NO_RESERVE_GIB = 32.0           # a VPR's memory reserve when no run on this grid has been measured yet
FLOW_FAILED = re.compile(r"\sfailed: (.*) \(took ([\d.]+) seconds")
NO_FIT = "Failed to find device which satisfies resource requirements"
UNROUTABLE = "unroutable with a channel width"
CLOCKS = re.compile(r"Netlist contains (\d+) clocks")
FMAX = re.compile(r"Final critical path delay \(least slack\): \S+ ns, Fmax: (\S+) MHz")
SIZE_FIELDS = ["benchmark", *NEED, "clocks", "clb_pct_of_original", "fits_every_file", "device_ok", "synth", "pack",
               "pack_s", "netlist_sha256", "note"]
RUN_FIELDS = ["file", "tile", "level", "benchmark", "seed", "status", "counts", "fmax_mhz", *NEED, "device_ok", "vpr_s",
              "peak_gib", "note"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def writeText(path: Path, text: str) -> None:
    """The whole file or the old one: written beside it, then renamed over it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def csvText(rows: list, fields: list) -> str:
    out = io.StringIO()
    w = csv.DictWriter(out, fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


def fmt(x, digits: int) -> str:
    return "" if x is None else f"{x:.{digits}f}"


def blank(x):
    return "" if x is None else x


def parseVpr(text: str) -> dict:
    """What a VPR log says: {"netlist": {block: count}, "device": {block: count}} from its last "Resource usage..."
    report (empty: none), "fmax" = the last final critical-path Fmax in MHz (None: none), "clocks" (None: none)."""
    out = {"netlist": {}, "device": {}, "fmax": None, "clocks": None}
    lines = text.splitlines()
    starts = [i for i, s in enumerate(lines) if s.startswith("Resource usage")]
    side = None
    for s in lines[starts[-1] + 1:] if starts else []:
        if s and not s[0].isspace():
            break
        m = re.fullmatch(r"\s*(Netlist|Architecture)\s*", s)
        if m:
            side = "netlist" if m.group(1) == "Netlist" else "device"
            continue
        m = re.fullmatch(r"\s*(\d+)\s+blocks of type:\s+(\S+)\s*", s)
        if m and side:
            out[side][m.group(2)] = out[side].get(m.group(2), 0) + int(m.group(1))
    f, c = FMAX.findall(text), CLOCKS.findall(text)
    try:
        out["fmax"] = float(f[-1]) if f else None
    except ValueError:
        out["fmax"] = None
    out["clocks"] = int(c[-1]) if c else None
    return out


def deviceDiff(device: dict, row: dict) -> str:
    """How VPR's block counts for a file differ from the file's row of fpga_table.csv ("": they do not)."""
    bad = [f"{t} {device.get(t, 0)} (table {int(row[k])})" for k, t in VPR_TILE.items() if device.get(t, 0) != int(row[k])]
    return "VPR's device has " + ", ".join(bad) if bad else ""


def readRun(sd: Path, row: dict) -> dict:
    """One VPR folder against its file's table row: status (missing, ok, no_fit, unroutable, error), the benchmark's
    blocks, the clocks, Fmax, whether VPR's device is the row's, the seconds, the peak memory in GiB, and a note. ok
    here = VPR ended OK on the row's device; the caller adds what else it needs (a run: an Fmax above 0)."""
    r = dict(status="missing", fmax=None, blocks={}, clocks=None, device_ok=None, vpr_s=None, peak=None, note="")
    flow = D._read(sd / "flow.log")
    ok, bad = D.FLOW_OK.search(flow), FLOW_FAILED.search(flow)
    if not ok and not bad:
        r["note"] = "cut before its end" if sd.exists() else "not run"
        return r
    out = D._read(sd / "vpr.out")
    p = parseVpr(D._read(sd / "vpr_stdout.log") or out)
    r.update(fmax=p["fmax"], clocks=p["clocks"], vpr_s=float(ok.group(1) if ok else bad.group(2)),
             peak=D._gib(sd / "vpr.out"))
    if p["netlist"]:
        r["blocks"] = {k: p["netlist"].get(VPR_TILE[k], 0) for k in NEED}
    diff = deviceDiff(p["device"], row) if p["device"] else ""
    if p["device"]:
        r["device_ok"] = not diff
    if ok and not p["device"]:
        r["status"], r["note"] = "error", "no resource report in the VPR log"
    elif ok and diff:
        r["status"], r["note"] = "error", diff
    elif ok:
        r["status"] = "ok"
    elif UNROUTABLE in out:
        r["status"] = "unroutable"
    elif NO_FIT in out:
        r["status"] = "no_fit"
        r["note"] = next((s.strip() for s in out.splitlines() if NO_FIT in s), "")[-200:]
    else:
        r["status"], r["note"] = "error", bad.group(1)
    return r


def benchFmax(rs: list) -> tuple:
    """(Fmax, counted seeds, spread in %) of one benchmark on one file, from its seeds' rows of flex_runs.csv: the
    mean of the seeds that count, and their range over that mean; (0.0, 0, None) if every seed ended no_fit or
    unroutable; (None, counted, None) while a seed is missing or in error."""
    f = [float(r["fmax_mhz"]) for r in rs if r["counts"]]
    if not rs or any(r["status"] in ("missing", "error") for r in rs):
        return None, len(f), None
    if not f:
        return 0.0, 0, None
    mean = sum(f) / len(f)
    return mean, len(f), 100 * (max(f) - min(f)) / mean


def flexScore(fmax: dict, base: dict):
    """F of one file: the geometric mean over the benchmarks of fmax[b] / base[b] (PLAN.md "Metrics"); 0.0 if a
    benchmark's Fmax is 0; None while a value is missing, or if a benchmark has no Fmax above 0 on the original."""
    if not base or any(fmax.get(b) is None or not base[b] or base[b] <= 0 for b in base):
        return None
    ratios = [fmax[b] / base[b] for b in base]
    if min(ratios) <= 0:
        return 0.0
    return math.exp(sum(math.log(x) for x in ratios) / len(ratios))


def estimateHours(left: int, seconds: float, peakGib: float, memAvailable: float, jobs: int, free: float) -> tuple:
    """(reserve GiB per run, runs at once, hours) for `left` runs that each take `seconds` and peak at peakGib: the
    memory gate's reserve (1.25 x the peak, at least its starting value) into the budget memAvailable - free."""
    reserve = max(D.Gate.RESERVE["vpr"], round(1.25 * peakGib, 2))
    atOnce = max(1, min(jobs, int((memAvailable - free) // reserve)))
    return reserve, atOnce, left * seconds / atOnce / 3600


class Ctx:
    """Where the runs read and write, and with which tools: the real folders, or a test's."""

    def __init__(self, work: Path = ROOT / "work" / "stage2", results: Path = ROOT / "dse" / "results" / "stage2",
                 archDir: Path = gen_arch.ARCH_DIR, table: Path = gen_arch.TABLE, tools: dict | None = None,
                 benchDir: Path = BENCH_DIR, benchmarks: tuple = BENCHMARKS, seeds: tuple = SEEDS,
                 estimates: dict | None = None, dspBenchmark: str = DSP_BENCHMARK):
        self.work, self.results, self.archDir, self.benchDir = Path(work), Path(results), Path(archDir), Path(benchDir)
        self.tools = tools or D.TOOLS
        self.benchmarks, self.seeds = tuple(benchmarks), tuple(seeds)
        self.estimates, self.dspBenchmark = estimates or CLB_ESTIMATE, dspBenchmark
        with open(table, newline="", encoding="utf-8") as f:
            self.rows = {r["file"]: r for r in csv.DictReader(f)}
        self.files = list(self.rows)
        if ORIGINAL not in self.rows:
            raise ValueError(f"{table} has no row for {ORIGINAL}")
        self.least = {k: min(int(r[k]) for r in self.rows.values()) for k in NEED}     # what the smallest file has

    def synthDir(self, b: str) -> Path:
        return self.work / "netlists" / b / "synth"

    def netlist(self, b: str) -> Path:
        return self.synthDir(b) / f"{b}.abc.blif"

    def packDir(self, b: str) -> Path:
        return self.work / "netlists" / b / "pack"

    def runDir(self, file: str, b: str, seed: int) -> Path:
        return self.work / "flex" / Path(file).stem / b / f"s{seed}"

    def synthDone(self, b: str) -> bool:
        return bool(D.FLOW_OK.search(D._read(self.synthDir(b).parent / "synth.log"))) and self.netlist(b).is_file()

    def synthCmd(self, b: str) -> list:
        py = self.tools["python"] if Path(self.tools["python"]).is_file() else None
        return build_vtr_command(Path(self.tools["flow"]), py, self.benchDir / f"{b}.v", self.archDir / ORIGINAL,
                                 WIDTH, SDC, self.synthDir(b)) + ["-end", "abc"]

    def vprCmd(self, file: str, b: str, seed: int) -> list:
        """A run's VPR command (PLAN.md "VTR runs"): stage 1's, on this file's one layout."""
        return ["/usr/bin/env", "time", "-v", self.tools["vpr"], self.archDir / file, b, "--circuit_file",
                self.netlist(b), "--route_chan_width", WIDTH, "--sdc_file", SDC, "--seed", seed, "--device",
                gen_arch.LAYOUT]

    def runs(self) -> list:
        """Every run (file, benchmark, seed), seed by seed, the original first."""
        return [(f, b, s) for s in self.seeds for f in self.files for b in self.benchmarks]

    def runRow(self, file: str, b: str, seed: int) -> dict:
        """One run's row of flex_runs.csv, from its folder."""
        row = self.rows[file]
        r = readRun(self.runDir(file, b, seed), row)
        if r["status"] == "ok" and not (r["fmax"] and r["fmax"] > 0):
            r["status"], r["note"] = "error", "no Fmax above 0 in the VPR log"
        ok = r["status"] == "ok"
        return {"file": file, "tile": row["tile"], "level": row["level"], "benchmark": b, "seed": seed,
                "status": r["status"], "counts": int(ok), "fmax_mhz": r["fmax"] if ok else "",
                **{k: blank(r["blocks"].get(k)) for k in NEED},
                "device_ok": "" if r["device_ok"] is None else int(r["device_ok"]), "vpr_s": blank(r["vpr_s"]),
                "peak_gib": blank(r["peak"]), "note": r["note"]}

    def sizeRows(self) -> list:
        """benchmark_sizes.csv's rows, from the synthesis and pack folders."""
        rows = []
        for b in self.benchmarks:
            r = readRun(self.packDir(b), self.rows[ORIGINAL])
            need = r["blocks"] if r["status"] == "ok" else {}
            synthLog = D._read(self.synthDir(b).parent / "synth.log")
            rows.append({
                "benchmark": b, **{k: blank(need.get(k)) for k in NEED}, "clocks": blank(r["clocks"]),
                "clb_pct_of_original": fmt(100 * need["clb"] / int(self.rows[ORIGINAL]["clb"]), 2) if need else "",
                "fits_every_file": int(all(need[k] <= self.least[k] for k in NEED)) if need else "",
                "device_ok": "" if r["device_ok"] is None else int(r["device_ok"]),
                "synth": "ok" if self.synthDone(b) else "failed" if synthLog else "not run", "pack": r["status"],
                "pack_s": blank(r["vpr_s"]),
                "netlist_sha256": sha256(self.netlist(b)) if self.netlist(b).is_file() else "", "note": r["note"]})
        return rows

    def largest(self, sizes: list):
        """The benchmark with the most CLBs, once every benchmark is packed (None before)."""
        if not sizes or any(s["clb"] == "" for s in sizes):
            return None
        return max(sizes, key=lambda s: s["clb"])["benchmark"]

    def scoreFields(self) -> list:
        per = [f"{k}_{b}" for b in self.benchmarks for k in ("fmax", "fmax0", "ratio", "seeds", "spread_pct")]
        return ["file", "tile", "level", "flexscore", "one_minus_f", *per, "note"]

    def scoreRows(self, results: dict) -> list:
        """flexscore.csv's rows, one per file but the original, from the runs' rows {(file, benchmark, seed): row}."""
        base = {b: benchFmax([results[(ORIGINAL, b, s)] for s in self.seeds]) for b in self.benchmarks}
        rows = []
        for f in self.files:
            if f == ORIGINAL:
                continue
            mine = {b: benchFmax([results[(f, b, s)] for s in self.seeds]) for b in self.benchmarks}
            F = flexScore({b: mine[b][0] for b in mine}, {b: base[b][0] for b in base})
            row = {"file": f, "tile": self.rows[f]["tile"], "level": self.rows[f]["level"], "flexscore": fmt(F, 4),
                   "one_minus_f": fmt(None if F is None else 1 - F, 4)}
            for b in self.benchmarks:
                (fm, n, spread), f0 = mine[b], base[b][0]
                row.update({f"fmax_{b}": fmt(fm, 3), f"fmax0_{b}": fmt(f0, 3), f"seeds_{b}": n,
                            f"ratio_{b}": fmt(fm / f0 if fm is not None and f0 else None, 4),
                            f"spread_pct_{b}": fmt(spread, 2)})
            open_ = [b for b in self.benchmarks if mine[b][0] is None or base[b][0] is None]
            dead = [b for b in self.benchmarks if base[b][0] is not None and base[b][0] <= 0]
            row["note"] = ("runs missing or in error: " + ", ".join(open_) if open_ else
                           "no Fmax on the original: " + ", ".join(dead) if dead else "")
            rows.append(row)
        return rows

    def allRows(self) -> dict:
        return {k: self.runRow(*k) for k in self.runs()}

    def writeTables(self, results: dict) -> None:
        """flex_runs.csv (file by file, then benchmark, then seed) and flexscore.csv from the runs' rows."""
        rows = [results[(f, b, s)] for f in self.files for b in self.benchmarks for s in self.seeds]
        writeText(self.results / "flex_runs.csv", csvText(rows, RUN_FIELDS))
        writeText(self.results / "flexscore.csv", csvText(self.scoreRows(results), self.scoreFields()))

    def estimate(self, results: dict, memAvailable: float, jobs: int, free: float) -> dict:
        """Step 3's cost from the timed run: its row (None: no such run yet), the runs left, and from estimateHours
        the reserve, the runs at once and the hours (None while the timed run has not ended ok)."""
        big = self.largest(self.sizeRows())
        timed = results.get((ORIGINAL, big, self.seeds[0])) if big else None
        left = sum(1 for r in results.values() if r["status"] in ("missing", "error"))
        est = dict(benchmark=big, run=timed, left=left, total=len(results), budget=memAvailable - free, reserve=None,
                   atOnce=None, hours=None)
        if timed and timed["status"] == "ok" and timed["peak_gib"] != "":
            est["reserve"], est["atOnce"], est["hours"] = estimateHours(left, float(timed["vpr_s"]),
                                                                        float(timed["peak_gib"]), memAvailable, jobs, free)
        return est


def gateChecks(sizes: list, est: dict, estimates: dict, dspBenchmark: str) -> list:
    """Step 2's gate to step 3 (PLAN.md): [(criterion, holds, what was found)] from benchmark_sizes.csv's rows and the
    estimate of step 3's cost."""
    def each(fn) -> str:
        return ", ".join(f"{s['benchmark']} {fn(s)}" for s in sizes)
    near = [s for s in sizes if s["clb"] != "" and 2 * s["clb"] >= estimates[s["benchmark"]]
            and s["clb"] <= 2 * estimates[s["benchmark"]]]
    dsp = next((s["dsp"] for s in sizes if s["benchmark"] == dspBenchmark), "")
    run = est["run"]
    return [
        ("1. every benchmark synthesizes and packs, and has one clock",
         bool(sizes) and all(s["synth"] == "ok" and s["pack"] == "ok" and s["clocks"] == 1 for s in sizes),
         each(lambda s: f"synth {s['synth']}, pack {s['pack']}, {s['clocks'] if s['clocks'] != '' else '?'} clock(s)")),
        ("2. VPR's blocks for the original equal its row of the table",
         bool(sizes) and all(s["device_ok"] == 1 for s in sizes),
         each(lambda s: {1: "equal", 0: "differ", "": "no report"}[s["device_ok"]])),
        ("3. every benchmark fits every file", bool(sizes) and all(s["fits_every_file"] == 1 for s in sizes),
         each(lambda s: "/".join(str(s[k]) for k in NEED) + " CLB/DSP/memory/IO")),
        ("4. the timed run ends ok and counts", bool(run) and run["status"] == "ok" and run["counts"] == 1,
         "no timed run" if not run else f"{est['benchmark']} on the original: {run['status']}"
         + (f", Fmax {float(run['fmax_mhz']):.1f} MHz" if run["status"] == "ok" else f" ({run['note']})")),
        (f"5. step 3's estimated wall time is at most {GATE_HOURS} h",
         est["hours"] is not None and est["hours"] <= GATE_HOURS,
         "no estimate" if est["hours"] is None else
         f"{est['hours']:.1f} h: {est['left']} runs left x {float(run['vpr_s']):.0f} s / {est['atOnce']} at once "
         f"(budget {est['budget']:.0f} GiB, {est['reserve']:.1f} GiB per run)"),
        ("6. the sizes are near the projection", bool(sizes) and len(near) == len(sizes) and dsp != "" and dsp > 0,
         each(lambda s: f"{s['clb']} CLBs (estimate {estimates[s['benchmark']]})") + f"; {dspBenchmark} uses {dsp} DSPs"),
    ]


def costText(est: dict) -> str:
    """run_cost.md: the timed run and what it says about step 3."""
    run = est["run"]
    head = f"# Step 2: the cost of one run\n\nWritten by `dse/stage2/run_flex.py`. Step 3 has {est['total']} runs.\n\n"
    if not run or run["status"] != "ok":
        why = "it has not run" if not run or run["status"] == "missing" else f"it ended {run['status']}: {run['note']}"
        return head + f"The timed run ({est['benchmark'] or 'the largest benchmark'} on `{ORIGINAL}`) gives no cost: {why}.\n"
    sec = float(run["vpr_s"])
    return head + (
        f"- **The timed run:** {est['benchmark']}, the benchmark with the most CLBs, on `{ORIGINAL}` with seed "
        f"{run['seed']}: Fmax {float(run['fmax_mhz']):.1f} MHz.\n"
        f"- **Time:** {sec:.0f} s ({sec / 60:.0f} min) of VPR, from packing to the final timing.\n"
        f"- **Peak memory:** {float(run['peak_gib']):.1f} GiB.\n"
        f"- **Step 3, when this was written:** {est['left']} runs left. The memory budget of {est['budget']:.0f} GiB "
        f"holds {est['atOnce']} at once at {est['reserve']:.1f} GiB a run, so about {est['hours']:.0f} h if every run "
        f"took as long as this one. The smaller benchmarks should take less.\n")


class Run:
    """One invocation of size or sweep: the tool processes through stage 1's memory gate and worker pool."""

    def __init__(self, ctx: Ctx, lg, gate, jobs: int, memGib: float):
        self.ctx, self.lg, self.gate, self.memGib = ctx, lg, gate, memGib
        self.pool = D.Pool(jobs)
        self.lock = threading.Lock()
        self.cache, self.errors, self.halt, self.failed = {}, 0, "", []

    def tool(self, cmd: list, log: Path, cwd: Path, tag: str) -> int:
        return D.run_tool(cmd, log, cwd, self.memGib, on_start=lambda pid: self.lg(f"{tag} start (pid {pid})"))

    def row(self, key: tuple, fresh: bool = False) -> dict:
        """A run's row; a run with an end is read once, then kept."""
        with self.lock:
            if fresh or key not in self.cache:
                r = self.ctx.runRow(*key)
                if r["status"] == "missing":
                    return r
                self.cache[key] = r
            return self.cache[key]

    def save(self) -> dict:
        results = {k: self.row(k) for k in self.ctx.runs()}
        with self.lock:
            self.ctx.writeTables(results)
        return results

    def flowLine(self, sd: Path, file: str, b: str, rc: int, dt: float) -> None:
        arch, net = self.ctx.archDir / file, self.ctx.netlist(b)
        status = "OK" if rc == 0 else f"failed: VPR {D._rc_text(rc)}"
        (sd / "flow.log").write_text(f"VPR, netlist {net} (sha256 {sha256(net)}), arch {arch} (sha256 {sha256(arch)})\n"
                                     f"{arch.stem}/{b}\t\t{status} (took {dt:.2f} seconds)\n")

    def synth(self, b: str) -> None:
        try:
            sd = self.ctx.synthDir(b)
            sd.mkdir(parents=True, exist_ok=True)
            with self.gate.hold("synth", f"{b} synth", synth_dir=sd):
                t0 = time.time()
                rc = self.tool(self.ctx.synthCmd(b), sd.parent / "synth.log", sd, f"{b} synth")
            pk = (D._gib(sd / "parmys.out"), D._gib(sd / "abc0.out"))
            self.gate.measured("parmys", pk[0])
            self.gate.measured("abc", pk[1])
            ok = self.ctx.synthDone(b)
            self.lg(f"{b} synth: {'OK' if ok else 'FAILED (' + D._rc_text(rc) + ')'} ({time.time() - t0:.0f} s; peaks "
                    f"Parmys {pk[0]} GiB, ABC {pk[1]} GiB)")
            if ok:
                self.pool.submit(D.VPR_FIRST, self.pack, b)
        except Exception as e:  # noqa: BLE001
            self.error(f"{b} synth", e)

    def pack(self, b: str) -> None:
        try:
            pd = self.ctx.packDir(b)
            pd.mkdir(parents=True, exist_ok=True)
            (pd / "flow.log").write_text("")
            with self.gate.hold("vpr", f"{b} pack"):
                t0 = time.time()
                rc = self.tool(self.ctx.vprCmd(ORIGINAL, b, self.ctx.seeds[0]) + ["--pack"], pd / "vpr.out", pd, f"{b} pack")
                dt = time.time() - t0
            self.flowLine(pd, ORIGINAL, b, rc, dt)
            r = readRun(pd, self.ctx.rows[ORIGINAL])
            self.lg(f"{b} pack: {r['status']} ({dt:.0f} s, peak {r['peak']} GiB)"
                    + (f" -> {r['blocks']}, {r['clocks']} clock(s)" if r["blocks"] else "")
                    + (f"; {r['note']}" if r["note"] else ""))
        except Exception as e:  # noqa: BLE001
            self.error(f"{b} pack", e)

    def vpr(self, file: str, b: str, seed: int) -> None:
        tag = f"{Path(file).stem} {b} seed {seed}"
        try:
            sd = self.ctx.runDir(file, b, seed)
            with self.gate.hold("vpr", tag):
                if self.halt:
                    return
                sd.mkdir(parents=True, exist_ok=True)
                (sd / "flow.log").write_text("")             # an earlier attempt's line no longer stands
                t0 = time.time()
                rc = self.tool(self.ctx.vprCmd(file, b, seed), sd / "vpr.out", sd, f"{tag}: VPR")
                dt = time.time() - t0
            self.flowLine(sd, file, b, rc, dt)
            self.gate.measured("vpr", D._gib(sd / "vpr.out"))
            r = self.row((file, b, seed), fresh=True)
            self.lg(f"{tag}: {r['status']} ({dt:.0f} s, peak {r['peak_gib']} GiB)"
                    + (f" -> Fmax {r['fmax_mhz']} MHz, CLB {r['clb']}, DSP {r['dsp']}, memory {r['mem']}, IO {r['io']}"
                       if r["status"] == "ok" else "") + (f"; {r['note']}" if r["note"] else ""))
            if r["status"] == "error":
                with self.lock:
                    self.errors += 1
                    if r["device_ok"] == 0:
                        self.halt = self.halt or f"VPR's blocks for {file} differ from fpga_table.csv"
                    elif self.errors >= MAX_ERRORS:
                        self.halt = self.halt or f"{self.errors} runs ended in error"
                if self.halt:
                    self.lg(f"STOP: {self.halt}; no new run starts, the running ones go on to their end")
            self.save()
        except Exception as e:  # noqa: BLE001
            self.error(tag, e)

    def error(self, what: str, e: Exception) -> None:
        self.failed.append(e)
        self.lg(f"ERROR {what}: {e!r}")

    def size(self) -> int:
        """Step 2: the syntheses, the packs, the tables, then the timed run."""
        ctx = self.ctx
        for b in ctx.benchmarks:
            if not ctx.synthDone(b):
                self.pool.submit(D.SYNTH, self.synth, b)
            elif readRun(ctx.packDir(b), ctx.rows[ORIGINAL])["status"] != "ok":
                self.lg(f"{b} synth: cached")
                self.pool.submit(D.VPR_FIRST, self.pack, b)
            else:
                self.lg(f"{b} synth and pack: cached")
        self.pool.run()
        sizes = ctx.sizeRows()
        writeText(ctx.results / "benchmark_sizes.csv", csvText(sizes, SIZE_FIELDS))
        big = ctx.largest(sizes)
        if big is None:
            self.lg("the timed run is not started: a benchmark has no size")
        else:
            key = (ORIGINAL, big, ctx.seeds[0])
            if self.row(key)["status"] in ("missing", "error"):
                self.lg(f"the timed run: {big} ({max(s['clb'] for s in sizes)} CLBs, the most) on {ORIGINAL}, seed {key[2]}")
                self.vpr(*key)
            else:
                self.lg(f"the timed run ({big} on {ORIGINAL}, seed {key[2]}): cached")
        results = self.save()
        est = ctx.estimate(results, D.mem_available_gib(), self.pool.jobs, self.gate.free)
        writeText(ctx.results / "run_cost.md", costText(est))
        timed = est["run"]["status"] if est["run"] else "not run"
        broken = len(self.failed) + len(self.pool.errors)
        rc = 0 if all(s["synth"] == "ok" and s["pack"] == "ok" for s in sizes) and timed == "ok" and not broken else 1
        self.lg(f"=== size: {sum(s['pack'] == 'ok' for s in sizes)}/{len(sizes)} benchmarks sized; timed run {timed}; "
                f"{broken} error(s) of the driver; exit {rc}")
        return rc

    def sweep(self) -> int:
        """Step 3: every run with no result yet."""
        ctx = self.ctx
        short = [b for b in ctx.benchmarks if not ctx.synthDone(b)]
        if short:
            self.lg(f"=== sweep not started: no netlist for {', '.join(short)} (run size first); exit 1")
            return 1
        todo = [k for k in ctx.runs() if self.row(k)["status"] in ("missing", "error")]
        peaks = [float(r["peak_gib"]) for r in self.cache.values() if r["peak_gib"] != ""]
        if peaks:
            self.gate.measured("vpr", max(peaks))
        else:
            self.gate.reserve["vpr"] = max(self.gate.reserve["vpr"], NO_RESERVE_GIB)
        self.lg(f"sweep: {len(todo)} of {len(ctx.runs())} runs to do; a VPR reserves {self.gate.reserve['vpr']} GiB")
        for f, b, s in todo:
            self.pool.submit(D.VPR_FIRST + ctx.seeds.index(s), self.vpr, f, b, s)
        self.pool.run()
        results = self.save()
        tally = {}
        for r in results.values():
            tally[r["status"]] = tally.get(r["status"], 0) + 1
        open_ = tally.get("missing", 0) + tally.get("error", 0)
        rc = 0 if not open_ and not self.halt and not self.failed and not self.pool.errors else 1
        self.lg(f"=== sweep: {', '.join(f'{n} {k}' for k, n in sorted(tally.items()))} of {len(results)} runs"
                + (f"; stopped: {self.halt}" if self.halt else "")
                + f"; {len(self.failed) + len(self.pool.errors)} error(s) of the driver; exit {rc}")
        return rc


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description="the VTR runs of DSE stage 2's flexibility side (PLAN.md steps 2 and 3)")
    ap.add_argument("command", nargs="?", choices=("size", "gate", "sweep", "tables"))
    ap.add_argument("--jobs", type=int, default=8, help="worker threads; the memory gate decides how many VPRs run at once")
    ap.add_argument("--free-gib", type=float, default=16, help="memory kept free besides a new process's reserve")
    ap.add_argument("--mem-gib", type=float, default=64, help="address-space cap per tool process")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return selfTest()
    if not a.command:
        ap.error("a command or --self-test")
    ctx = Ctx()
    if a.command in ("gate", "tables"):
        results = ctx.allRows()
        if a.command == "tables":
            writeText(ctx.results / "benchmark_sizes.csv", csvText(ctx.sizeRows(), SIZE_FIELDS))
            ctx.writeTables(results)
            print(f"run_flex tables: wrote benchmark_sizes.csv, flex_runs.csv and flexscore.csv in "
                  f"{ctx.results.relative_to(ROOT)}/")
            return 0
        checks = gateChecks(ctx.sizeRows(), ctx.estimate(results, D.mem_available_gib(), a.jobs, a.free_gib),
                            ctx.estimates, ctx.dspBenchmark)
        for what, holds, found in checks:
            print(f"{'PASS' if holds else 'FAIL'}  {what}\n      {found}")
        ok = all(holds for _, holds, _ in checks)
        print("run_flex gate: " + ("every criterion holds: step 3 may start" if ok else
                                   "a criterion fails: step 3 does not start"))
        return 0 if ok else 1
    lg = D.RunLog(ctx.work / "run_flex.log")
    budget = round(D.mem_available_gib() - a.free_gib, 1)
    gate = D.Gate(budget, a.free_gib, a.jobs, log=lg)
    (ctx.work / "run_flex.pid").write_text(f"{os.getpid()}\n")
    run = Run(ctx, lg, gate, a.jobs, a.mem_gib)
    left = sum(1 for k in ctx.runs() if run.row(k)["status"] in ("missing", "error"))
    disk = shutil.disk_usage(ctx.work).free / 1e9
    lg(f"=== run_flex {a.command}: pid {os.getpid()}, {len(ctx.files)} files x {len(ctx.benchmarks)} benchmarks x seeds "
       f"{ctx.seeds}, {left} runs without a result; jobs {a.jobs}, cap {a.mem_gib} GiB/process; gate: budget {budget} GiB, "
       f"free >= {a.free_gib} GiB + reserve, reserves {gate.reserve} GiB; disk free {disk:.0f} GB")
    if a.command == "sweep" and disk < left * DISK_GB_PER_RUN:
        lg(f"=== not started: {disk:.0f} GB free on the disk, {left * DISK_GB_PER_RUN:.0f} GB needed; exit 1")
        return 1
    return run.size() if a.command == "size" else run.sweep()


# ---------------------------------------------------------------------------------------------------------------- tests
_FAKE_FLOW = r'''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
a = sys.argv[1:]
circ, arch, temp = Path(a[0]), Path(a[1]), Path(a[a.index("-temp_dir") + 1])
spec = json.loads(Path(os.environ["FAKE_SPEC"]).read_text())
with open(os.environ["FAKE_CALLS"], "a") as f:
    f.write("synth " + chr(31).join(a) + "\n")
(temp / "parmys.out").write_text("\tMaximum resident set size (kbytes): 2097152\n")
(temp / "abc0.out").write_text("\tMaximum resident set size (kbytes): 1048576\n")
rc = spec.get("synth_rc", {}).get(circ.stem, 0)
if rc == 0:
    (temp / f"{circ.stem}.abc.blif").write_text(f".model {circ.stem}\n.end\n")
    print(f"{arch.stem}/{circ.stem}\t\tOK (took 1.50 seconds)")
else:
    print(f"{arch.stem}/{circ.stem}\t\tfailed: parmys (took 1.00 seconds)")
sys.exit(rc)
'''

_FAKE_VPR = r'''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
a = sys.argv[1:]
arch, b, seed, pack = Path(a[0]), a[1], a[a.index("--seed") + 1], "--pack" in a
spec = json.loads(Path(os.environ["FAKE_SPEC"]).read_text())
v = dict(spec["bench"][b], **spec.get("run", {}).get(f"{arch.stem}/{b}/{seed}", {}))
if pack:
    v = dict(spec["bench"][b], **spec.get("pack", {}).get(b, {}))
with open(os.environ["FAKE_CALLS"], "a") as f:
    f.write(("pack " if pack else "vpr ") + chr(31).join(a) + "\n")
dev = dict(spec["device"][arch.name], **v.get("device", {}))
log = f"Netlist contains {v.get('clocks', 1)} clocks\n"
if v.get("nofit"):
    log += "Error 1: Failed to find device which satisfies resource requirements required: clb: 9 (available clb: 1)\n"
else:
    log += "Resource usage...\n" + "".join(
        f"\tNetlist\n\t\t{v['res'].get(t, 0)}\tblocks of type: {t}\n\tArchitecture\n\t\t{n}\tblocks of type: {t}\n"
        for t, n in dev.items()) + "\nDevice Utilization: 0.10 (target 1.00)\n"
rc = 1 if v.get("nofit") or v.get("unroutable") else v.get("rc", 0)
if v.get("unroutable"):
    log += "Routing failed.\nCircuit is unroutable with a channel width factor of 300.\n"
elif rc == 0 and not pack and v.get("fmax") is not None:
    log += f"Final critical path delay (least slack): {1000 / v['fmax']:.4f} ns, Fmax: {v['fmax']} MHz\n"
Path("vpr_stdout.log").write_text(log)
print(log, end="")
sys.exit(rc)
'''

_LOG = """Netlist contains 1 clocks
FPGA sized to 317 x 317: 100489 grid tiles (stage2)

Resource usage...
\tNetlist
\t\t114\tblocks of type: io
\tArchitecture
\t\t10080\tblocks of type: io
\tNetlist
\t\t5480\tblocks of type: clb
\tArchitecture
\t\t86625\tblocks of type: clb
\tNetlist
\t\t0\tblocks of type: wc
\tArchitecture
\t\t0\tblocks of type: wc
\tNetlist
\t\t8\tblocks of type: dsp_top
\tArchitecture
\t\t1560\tblocks of type: dsp_top
\tNetlist
\t\t168\tblocks of type: memory
\tArchitecture
\t\t3140\tblocks of type: memory

Device Utilization: 0.07 (target 1.00)
\tBlock Utilization: 0.01 Type: io
Placement estimated critical path delay (least slack): 8.27071 ns, Fmax: 120.909 MHz
Final critical path delay (least slack): 9.4951 ns, Fmax: 105.317 MHz
"""


def selfTest() -> int:
    done = [0]

    def want(what: str, got, exp) -> None:
        done[0] += 1
        if got != exp:
            raise AssertionError(f"{what}: {got!r}, expected {exp!r}")

    def near(what: str, got: float, exp: float) -> None:
        done[0] += 1
        if got is None or abs(got - exp) > 1e-9 * max(1.0, abs(exp)):
            raise AssertionError(f"{what}: {got!r}, expected {exp!r}")

    # 1. the log parser: the real format, then what can go wrong with it
    orig = {"clb": "86625", "dsp": "1560", "mem": "3140", "io": "10080", "dpe_tiles": "0"}
    p = parseVpr(_LOG)
    want("netlist", p["netlist"], {"io": 114, "clb": 5480, "wc": 0, "dsp_top": 8, "memory": 168})
    want("device", p["device"], {"io": 10080, "clb": 86625, "wc": 0, "dsp_top": 1560, "memory": 3140})
    want("Fmax: the final one, not the placement estimate", (p["fmax"], p["clocks"]), (105.317, 1))
    want("the device is the table's", deviceDiff(p["device"], orig), "")
    want("one CLB more in the table", deviceDiff(p["device"], {**orig, "clb": "86626"}),
         "VPR's device has clb 86625 (table 86626)")
    want("a block VPR does not list", deviceDiff({k: v for k, v in p["device"].items() if k != "wc"}, {**orig, "dpe_tiles": "280"}),
         "VPR's device has wc 0 (table 280)")
    want("an empty log", parseVpr(""), {"netlist": {}, "device": {}, "fmax": None, "clocks": None})
    want("no final Fmax", parseVpr(_LOG.replace("Final critical", "Final-critical"))["fmax"], None)
    want("an Fmax that is no number", parseVpr("Final critical path delay (least slack): nan ns, Fmax: x MHz\n")["fmax"], None)
    want("two reports: the last one", parseVpr(_LOG + _LOG.replace("5480", "77"))["netlist"]["clb"], 77)
    want("two clocks", parseVpr(_LOG.replace("contains 1 clocks", "contains 2 clocks"))["clocks"], 2)
    want("a tile listed twice adds up", parseVpr("Resource usage...\n\tArchitecture\n\t\t3\tblocks of type: io\n\t\t4\tblocks of type: io\n")["device"], {"io": 7})
    want("counts before a side are dropped", parseVpr("Resource usage...\n\t\t3\tblocks of type: io\n")["device"], {})

    # 2. FlexScore by hand
    def seedRows(*fs) -> list:
        return [{"status": "ok" if isinstance(f, (int, float)) else f, "counts": int(isinstance(f, (int, float))),
                 "fmax_mhz": f if isinstance(f, (int, float)) else ""} for f in fs]
    want("three seeds", benchFmax(seedRows(90.0, 100.0, 110.0)), (100.0, 3, 20.0))
    want("one seed", benchFmax(seedRows(80.0)), (80.0, 1, 0.0))
    want("one seed unroutable: the mean of the others", benchFmax(seedRows(90.0, "unroutable", 110.0)), (100.0, 2, 20.0))
    want("all unroutable or too small", benchFmax(seedRows("unroutable", "no_fit", "unroutable")), (0.0, 0, None))
    want("a seed missing", benchFmax(seedRows(90.0, "missing", 110.0)), (None, 2, None))
    want("a seed in error", benchFmax(seedRows("error", "unroutable")), (None, 0, None))
    want("no seed at all", benchFmax([]), (None, 0, None))
    near("two benchmarks", flexScore({"a": 80.0, "b": 45.0}, {"a": 100.0, "b": 50.0}), math.sqrt(0.8 * 0.9))
    near("unchanged", flexScore({"a": 100.0}, {"a": 100.0}), 1.0)
    near("faster than the original", flexScore({"a": 121.0, "b": 100.0}, {"a": 100.0, "b": 100.0}), 1.1)
    want("a benchmark at 0", flexScore({"a": 80.0, "b": 0.0}, {"a": 100.0, "b": 50.0}), 0.0)
    want("a benchmark missing", flexScore({"a": 80.0, "b": None}, {"a": 100.0, "b": 50.0}), None)
    want("a benchmark absent", flexScore({"a": 80.0}, {"a": 100.0, "b": 50.0}), None)
    want("the original at 0", flexScore({"a": 80.0, "b": 45.0}, {"a": 100.0, "b": 0.0}), None)
    want("the original missing", flexScore({"a": 80.0}, {"a": None}), None)
    want("no benchmark", flexScore({}, {}), None)

    # 3. the cost estimate by hand (the gate's reserve starts at 12 GiB)
    want("the reserve's floor", D.Gate.RESERVE["vpr"], 12.0)
    r = estimateHours(311, 1800.0, 20.0, 110.0, 8, 16.0)
    want("20 GiB a run in 94 GiB", r[:2], (25.0, 3))
    near("its hours", r[2], 311 * 1800 / 3 / 3600)
    want("a small peak: the floor", estimateHours(10, 60.0, 1.0, 110.0, 8, 16.0)[:2], (12.0, 7))
    want("the jobs cap", estimateHours(10, 60.0, 1.0, 110.0, 4, 16.0)[1], 4)
    want("a budget below one reserve: still one at a time", estimateHours(10, 60.0, 40.0, 30.0, 8, 16.0)[:2], (50.0, 1))
    near("nothing left", estimateHours(0, 60.0, 1.0, 110.0, 8, 16.0)[2], 0.0)

    # 4. the gate by hand: each criterion alone
    def size(b: str, clb: int, dsp: int = 0, **kw) -> dict:
        return dict(dict(benchmark=b, clb=clb, dsp=dsp, mem=3, io=20, clocks=1, fits_every_file=1, device_ok=1,
                         synth="ok", pack="ok"), **kw)
    ests = {"x": 100, "y": 50}
    run = dict(status="ok", counts=1, fmax_mhz=100.0, vpr_s=600.0, note="", seed=11)

    def est(hours=10.0, r=run) -> dict:
        return dict(benchmark="x", run=r, left=311, total=312, budget=94.0, reserve=25.0, atOnce=3, hours=hours)

    def gate(sizes=None, e=None) -> list:
        return [h for _, h, _ in gateChecks([size("x", 120), size("y", 50, 4)] if sizes is None else sizes,
                                            e or est(), ests, "y")]
    want("all hold", gate(), [True] * 6)
    want("two clocks", gate([size("x", 120, clocks=2), size("y", 50, 4)]), [False, True, True, True, True, True])
    want("a synthesis failed", gate([size("x", 120, synth="failed"), size("y", 50, 4)])[0], False)
    want("a pack in error", gate([size("x", "", pack="error", clocks="", fits_every_file="", device_ok=""), size("y", 50, 4)]),
         [False, False, False, True, True, False])
    want("VPR's device differs", gate([size("x", 120, device_ok=0), size("y", 50, 4)]), [True, False, True, True, True, True])
    want("a benchmark too large for a file", gate([size("x", 120, fits_every_file=0), size("y", 50, 4)])[2], False)
    want("no timed run", gate(e=est(None, None)), [True, True, True, False, False, True])
    want("the timed run unroutable", gate(e=est(None, dict(run, status="unroutable", counts=0)))[3:5], [False, False])
    want("exactly the limit", gate(e=est(float(GATE_HOURS)))[4], True)
    want("over the limit", gate(e=est(GATE_HOURS + 0.01))[4], False)
    want("half and twice the estimate", gate([size("x", 50), size("y", 100, 4)])[5], True)
    want("below half", gate([size("x", 49), size("y", 50, 4)])[5], False)
    want("above twice", gate([size("x", 120), size("y", 101, 4)])[5], False)
    want("the DSP benchmark without a DSP", gate([size("x", 120), size("y", 50, 0)])[5], False)
    want("no benchmark", gate([], est())[:3], [False, False, False])

    # 5. size, gate and sweep on fake tools: 2 files x 2 benchmarks x 2 seeds
    td = Path(tempfile.mkdtemp(prefix="run_flex_test_", dir=ROOT / "work" / "tmp"))
    for name, text in (("flow.py", _FAKE_FLOW), ("vpr", _FAKE_VPR)):
        (td / name).write_text(text)
        (td / name).chmod(0o755)
    for d in ("arch", "bench"):
        (td / d).mkdir()
    for f in (ORIGINAL, "t_05.xml"):
        (td / "arch" / f).write_text(f"<architecture/><!-- {f} -->\n")
    for b in ("b1", "b2"):
        (td / "bench" / f"{b}.v").write_text(f"module {b}(); endmodule\n")
    table = [dict(dict.fromkeys(gen_arch.FIELDS, ""), file=ORIGINAL, level="0", clb="1000", dsp="40", mem="60", io="80", dpe_tiles="0"),
             dict(dict.fromkeys(gen_arch.FIELDS, ""), file="t_05.xml", tile="t", level="5", clb="900", dsp="38", mem="57", io="80", dpe_tiles="10")]
    (td / "table.csv").write_text(csvText(table, gen_arch.FIELDS))
    spec = {"device": {ORIGINAL: {"io": 80, "clb": 1000, "wc": 0, "dsp_top": 40, "memory": 60},
                       "t_05.xml": {"io": 80, "clb": 900, "wc": 10, "dsp_top": 38, "memory": 57}},
            "bench": {"b1": {"fmax": 100.0, "res": {"clb": 120, "dsp_top": 0, "memory": 3, "io": 20}},
                      "b2": {"fmax": 200.0, "res": {"clb": 50, "dsp_top": 4, "memory": 0, "io": 10}}},
            "run": {"original/b1/13": {"fmax": 110.0}, "t_05/b1/11": {"fmax": 90.0}, "t_05/b1/13": {"fmax": 80.0},
                    "t_05/b2/11": {"fmax": 180.0}, "t_05/b2/13": {"fmax": 190.0}}}
    calls = td / "calls.log"
    os.environ.update(FAKE_SPEC=str(td / "spec.json"), FAKE_CALLS=str(calls))

    def setSpec() -> None:
        (td / "spec.json").write_text(json.dumps(spec))

    def newCalls() -> list:
        """The tool calls since the last look: (kind, file stem, benchmark, seed) per VPR, ("synth", benchmark)."""
        lines = calls.read_text().splitlines() if calls.is_file() else []
        calls.write_text("")
        out = []
        for line in lines:
            kind, args = line.split(" ", 1)
            a = args.split(chr(31))
            out.append((kind, Path(a[0]).stem) if kind == "synth" else (kind, Path(a[0]).stem, a[1], int(a[a.index("--seed") + 1])))
        return out
    setSpec()
    ctx = Ctx(work=td / "work", results=td / "results", archDir=td / "arch", table=td / "table.csv",
              tools=dict(flow=td / "flow.py", python=td / "no_python", vpr=td / "vpr"), benchDir=td / "bench",
              benchmarks=("b1", "b2"), seeds=(11, 13), estimates={"b1": 100, "b2": 50}, dspBenchmark="b2")
    lines = []

    def newRun() -> Run:
        gate_ = D.Gate(1000.0, 0.0, 4, 0.0, meminfo=lambda: 10.0 ** 6, poll_s=0.01)
        return Run(ctx, lambda m: lines.append(m), gate_, 1, 8.0)

    def cut(*keys) -> None:
        for k in keys:
            (ctx.runDir(*k) / "flow.log").write_text("")

    def status(results: dict) -> dict:
        return {f"{Path(f).stem}/{b}/{s}": r["status"] for (f, b, s), r in results.items()}
    want("the runs, seed by seed, the original first", ctx.runs()[:5],
         [(ORIGINAL, "b1", 11), (ORIGINAL, "b2", 11), ("t_05.xml", "b1", 11), ("t_05.xml", "b2", 11), (ORIGINAL, "b1", 13)])
    want("nothing run yet", set(status(ctx.allRows()).values()), {"missing"})
    want("size", newRun().size(), 0)
    want("its tool calls", newCalls(), [("synth", "b1"), ("pack", "original", "b1", 11), ("synth", "b2"),
                                        ("pack", "original", "b2", 11), ("vpr", "original", "b1", 11)])
    cmd = [str(x) for x in ctx.vprCmd("t_05.xml", "b2", 13)]
    want("a run's command", cmd, ["/usr/bin/env", "time", "-v", str(td / "vpr"), str(td / "arch" / "t_05.xml"), "b2",
                                  "--circuit_file", str(td / "work" / "netlists" / "b2" / "synth" / "b2.abc.blif"),
                                  "--route_chan_width", "300", "--sdc_file", str(ROOT / "dse" / "vtr" / "clock.sdc"),
                                  "--seed", "13", "--device", "stage2"])
    want("its paths are absolute", all(Path(x).is_absolute() for x in cmd if "/" in x), True)
    want("the synthesis command's end", [str(x) for x in ctx.synthCmd("b1")][1:4] + [str(x) for x in ctx.synthCmd("b1")][-2:],
         [str(td / "flow.py"), str(td / "bench" / "b1.v"), str(td / "arch" / ORIGINAL), "-end", "abc"])
    sizes = list(csv.DictReader(io.StringIO((td / "results" / "benchmark_sizes.csv").read_text())))
    want("the sizes", [(s["benchmark"], s["clb"], s["dsp"], s["mem"], s["io"], s["clocks"], s["fits_every_file"],
                        s["device_ok"], s["synth"], s["pack"], s["clb_pct_of_original"]) for s in sizes],
         [("b1", "120", "0", "3", "20", "1", "1", "1", "ok", "ok", "12.00"), ("b2", "50", "4", "0", "10", "1", "1", "1", "ok", "ok", "5.00")])
    want("the netlist's hash", sizes[0]["netlist_sha256"], hashlib.sha256(b".model b1\n.end\n").hexdigest())
    want("the cost names the largest", "b1, the benchmark with the most CLBs" in (td / "results" / "run_cost.md").read_text(), True)
    est_ = ctx.estimate(ctx.allRows(), 110.0, 8, 16.0)
    want("the estimate", (est_["benchmark"], est_["left"], est_["total"], est_["reserve"], est_["atOnce"]), ("b1", 7, 8, 12.0, 7))
    want("the gate holds", [h for _, h, _ in gateChecks(ctx.sizeRows(), est_, ctx.estimates, ctx.dspBenchmark)], [True] * 6)
    want("size again: nothing to do", (newRun().size(), newCalls()), (0, []))

    want("sweep", newRun().sweep(), 0)
    want("its 7 runs, in order", newCalls(), [("vpr", "original", "b2", 11), ("vpr", "t_05", "b1", 11), ("vpr", "t_05", "b2", 11),
                                              ("vpr", "original", "b1", 13), ("vpr", "original", "b2", 13),
                                              ("vpr", "t_05", "b1", 13), ("vpr", "t_05", "b2", 13)])
    runs = list(csv.DictReader(io.StringIO((td / "results" / "flex_runs.csv").read_text())))
    want("8 rows, all counted", [(r["status"], r["counts"], r["device_ok"]) for r in runs], [("ok", "1", "1")] * 8)
    want("the rows, file by file", [(r["file"], r["benchmark"], r["seed"]) for r in runs[:5]],
         [(ORIGINAL, "b1", "11"), (ORIGINAL, "b1", "13"), (ORIGINAL, "b2", "11"), (ORIGINAL, "b2", "13"), ("t_05.xml", "b1", "11")])
    want("a row", {k: runs[4][k] for k in ("file", "tile", "level", "benchmark", "seed", "fmax_mhz", "clb", "dsp", "mem", "io")},
         dict(file="t_05.xml", tile="t", level="5", benchmark="b1", seed="11", fmax_mhz="90.0", clb="120", dsp="0", mem="3", io="20"))

    def score() -> dict:
        rows = list(csv.DictReader(io.StringIO((td / "results" / "flexscore.csv").read_text())))
        want("one row but the original's", [r["file"] for r in rows], ["t_05.xml"])
        return rows[0]
    s = score()
    F = math.sqrt((85.0 / 105.0) * (185.0 / 200.0))
    want("FlexScore by hand", (s["flexscore"], s["one_minus_f"], s["note"]), (f"{F:.4f}", f"{1 - F:.4f}", ""))
    want("b1's columns", [s[f"{k}_b1"] for k in ("fmax", "fmax0", "ratio", "seeds", "spread_pct")],
         ["85.000", "105.000", f"{85 / 105:.4f}", "2", f"{100 * 10 / 85:.2f}"])
    want("sweep again: nothing to do", (newRun().sweep(), newCalls()), (0, []))

    cut(("t_05.xml", "b2", 13))
    results = ctx.allRows()
    want("a cut run is missing", (results[("t_05.xml", "b2", 13)]["status"], results[("t_05.xml", "b2", 13)]["note"]),
         ("missing", "cut before its end"))
    want("no F while it is", [(r["flexscore"], r["note"]) for r in ctx.scoreRows(results)], [("", "runs missing or in error: b2")])
    want("sweep runs it alone", (newRun().sweep(), newCalls()), (0, [("vpr", "t_05", "b2", 13)]))
    want("F is back", score()["flexscore"], f"{F:.4f}")

    spec["run"]["t_05/b2/11"], spec["run"]["t_05/b2/13"] = {"unroutable": True}, {"unroutable": True}
    setSpec()
    cut(("t_05.xml", "b2", 11), ("t_05.xml", "b2", 13))
    want("a benchmark unroutable on both seeds: a result", (newRun().sweep(), len(newCalls())), (0, 2))
    s = score()
    want("its F is 0", (s["flexscore"], s["one_minus_f"], s["fmax_b2"], s["seeds_b2"], s["note"]), ("0.0000", "1.0000", "0.000", "0", ""))
    want("an unroutable run is not repeated", (newRun().sweep(), newCalls()), (0, []))

    spec["run"]["t_05/b1/13"] = {"rc": 3}
    setSpec()
    cut(("t_05.xml", "b1", 13))
    r1 = newRun()
    want("a run in error: exit 1, no stop", (r1.sweep(), newCalls(), r1.halt), (1, [("vpr", "t_05", "b1", 13)], ""))
    row = ctx.runRow("t_05.xml", "b1", 13)
    want("its row", (row["status"], row["counts"], row["fmax_mhz"], row["note"]), ("error", 0, "", "VPR exit 3"))
    want("no F while a run is in error", score()["flexscore"], "")
    spec["run"]["t_05/b1/13"] = {"nofit": True}
    setSpec()
    want("the error is repeated; too small for the file is a result", (newRun().sweep(), newCalls()), (0, [("vpr", "t_05", "b1", 13)]))
    row = ctx.runRow("t_05.xml", "b1", 13)
    want("no_fit", (row["status"], row["device_ok"], NO_FIT in row["note"]), ("no_fit", "", True))
    s = score()
    want("the other seed still counts", (s["fmax_b1"], s["seeds_b1"], s["flexscore"]), ("90.000", "1", "0.0000"))

    spec["run"]["t_05/b1/11"] = {"fmax": 90.0, "device": {"clb": 901}}
    spec["run"]["t_05/b1/13"] = {"fmax": 80.0}
    setSpec()
    cut(("t_05.xml", "b1", 11), ("t_05.xml", "b2", 11), ("t_05.xml", "b1", 13))
    r2 = newRun()
    want("VPR's device differs from the table: the sweep stops", (r2.sweep(), newCalls(), r2.halt),
         (1, [("vpr", "t_05", "b1", 11)], "VPR's blocks for t_05.xml differ from fpga_table.csv"))
    row = ctx.runRow("t_05.xml", "b1", 11)
    want("that run", (row["status"], row["device_ok"], row["note"]), ("error", 0, "VPR's device has clb 901 (table 900)"))
    spec["run"].update({"t_05/b1/11": {"rc": 1}, "t_05/b2/11": {"rc": 1}, "t_05/b1/13": {"rc": 1}, "t_05/b2/13": {"rc": 1}})
    setSpec()
    cut(("t_05.xml", "b2", 13))
    r3 = newRun()
    want(f"{MAX_ERRORS} errors: the sweep stops before the fourth", (r3.sweep(), len(newCalls()), r3.halt),
         (1, MAX_ERRORS, f"{MAX_ERRORS} runs ended in error"))
    spec["run"]["t_05/b1/11"] = {"fmax": None}
    setSpec()
    newRun().sweep()
    row = ctx.runRow("t_05.xml", "b1", 11)
    want("a run that ends OK with no Fmax is an error", (row["status"], row["note"]), ("error", "no Fmax above 0 in the VPR log"))
    newCalls()
    del os.environ["FAKE_SPEC"], os.environ["FAKE_CALLS"]
    print(f"run_flex self-test ({td.relative_to(ROOT)}): ALL PASS ({done[0]} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
