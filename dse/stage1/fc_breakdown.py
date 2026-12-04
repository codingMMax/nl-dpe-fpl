#!/usr/bin/env python3
"""fc_breakdown.py — the FC builds' area and latency split in %, as one markdown table, for the old or the new design.

--old  the old design: the 40-bit crossbar port (5 bytes per cycle each way), the pre-bit-plane RTL on the old,
       logic-only tiles. `dse/results/stage1/old/` (frozen copies of git 5287081 and 958ce53; `data.py --check-old`).
--new  the new design: the crossbar port R bits in and C bits out per cycle (bit planes), the bit-plane RTL on the
       row-parallel tiles. `dse/results/stage1/new/` and the live critical paths `dse/results/stage1/critical_path.json`.
Per build (`dse/stage1/data.py` `tablePath`, `criticalPath`):
- area: VPR's counts from `<design>/fc_priced_results_<design>.csv`, checked against `<design>/fc_vtr_results_<design>.csv`
  and the priced total. Parts in grid cells (66,117 MWTA each): DPE = the crossbar tiles, CLB = 1 cell each, BRAM =
  2 cells each (the memory tile is 1 x 2). Old: on every build with V > 1 the one BRAM is the GEMM's adder tree (Yosys
  inferred its register array as a memory and Parmys built it from a RAM block; LEDGER 2026-10-15), so CLB leaves the
  tree out. New: no BRAM; the GEMM's bit-serial tree is in the CLBs.
- latency: the simulator's critical path by kind: load = dpe_load, fire = dpe_compute + dpe_drain, drain = stream (the
  output words on the port), reduction = logic (the tree's registered levels and the output register). Every build is
  checked against its pass's closed form, with rows = K if V = 1 else R and cols = N if H = 1 else C:
    old (`git show v2-final:v2/sim/spec/dpe_nldpe.md` §5.3, `gemm.md` §5.2): load ceil(8 rows / 40), fire P + 2 = 10,
        drain ceil(8 cols / 40), reduction ceil(log2 V) + 1;
    new (`rtl/spec/xbar.md` §4, `rtl/spec/gemm.md` §5): load 1 (plane 0 lands), fire P + 1 = 9 (the 8 plane fires, planes
        1-7 landing in their shadow, then the ACAM), drain P = 8 (the output plane words), reduction ceil(log2 V) + 1.
--both prints the two side by side in one table: the old design's columns, then the new design's, per config and GEMV
       (a config one design does not have shows "—" on that side).
Usage (from the repository root): python3 dse/stage1/fc_breakdown.py --old|--new|--both [CONFIG ... | all]
                                  (default: 128x64 512x256; all = every config of the design, of both with --both)
                                  python3 dse/stage1/fc_breakdown.py --self-test
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dse.stage1 import data  # noqa: E402
from dse.space import FC_SHAPES  # noqa: E402

CELL_MWTA = 66117                           # one grid cell: a CLB tile with its routing, 2239 um^2
BRAM_CELLS = 2                              # the memory tile is 1 x 2 cells
PORT_BITS, P = 40, 8                        # the old port: 5 bytes per cycle each way; 8 bit-slices (planes)
AREA_PARTS = ("DPE", "CLB", "BRAM")
LAT_PARTS = ("load", "fire", "drain", "reduction")
KIND_PART = {"dpe_load": "load", "dpe_compute": "fire", "dpe_drain": "fire", "stream": "drain", "logic": "reduction"}
DEFAULT_CONFIGS = ("128x64", "512x256")
TITLE = {"old": "**FC, old design (40-bit port): area and latency split per build, in %**",
         "new": "**FC, new design (R bits in, C bits out per cycle): area and latency split per build, in %**",
         "both": "**FC, old design (40-bit port) and new design (R bits in, C bits out per cycle) side by side: area and "
                 "latency split per build, in %**"}
SHORT = {"DPE": "DPE", "CLB": "CLB", "BRAM": "BRAM", "load": "load", "fire": "fire", "drain": "drain",
         "reduction": "red."}
_SHARES = ("All values in %. DPE / CLB / BRAM: shares of the build's area in grid cells (DPE = the crossbar tiles, "
           "CLB = 1 cell each, BRAM = 2 cells each); load / fire / drain / reduction: shares of its cycles on the "
           "critical path.")
NOTE = {
    "old": _SHARES + """
Old design, 40-bit port: area = VPR's counts priced on the old tiles (`results/old/fc_priced_results_old.csv`); cycles = the old simulator's critical path (`results/old/critical_path_old.json`). Every build matches load ⌈8·rows/40⌉, fire 10, drain ⌈8·cols/40⌉, reduction ⌈log₂V⌉ + 1.
On every build with V > 1 the BRAM is the adder tree (Parmys built its register array from a RAM block), so CLB leaves the tree out.""",
    "new": _SHARES + """
New design, R bits in and C bits out per cycle: area = VPR's counts priced on the row-parallel tiles (`results/new/fc_priced_results_new.csv`); cycles = the simulator's critical path (`results/critical_path.json`). Every build matches load 1, fire 9, drain 8, reduction ⌈log₂V⌉ + 1: plane 0 lands (load), the 8 planes fire as they land and the ACAM follows (fire), the 8 output plane words leave (drain).
No BRAM: the GEMM's bit-serial adder tree is in the CLBs.""",
    "both": """All values in %. DPE / CLB / BRAM: shares of the build's grid cells (DPE = the crossbar tiles, CLB = 1 cell each, BRAM = 2 cells each); load / fire / drain / red. (reduction): shares of its cycles on the critical path. "—": the design has no build at that config (old: 12 configs, R up to 1024 and 128×256; new: 9, with 64×64).
Old, 40-bit port (`results/old/`): every build matches load ⌈8·rows/40⌉, fire 10, drain ⌈8·cols/40⌉, reduction ⌈log₂V⌉ + 1; on every build with V > 1 the BRAM is the adder tree (Parmys built its register array from a RAM block), so CLB leaves the tree out.
New, R bits in and C bits out per cycle (`results/new/`, `results/critical_path.json`): every build matches load 1, fire 9, drain 8, reduction ⌈log₂V⌉ + 1 (the 8 planes fire as they land); no BRAM, the bit-serial tree is in the CLBs.""",
}


def ceilDiv(a: int, b: int) -> int:
    return -(-a // b)


def closedForm(design: str, K: int, N: int, R: int, C: int) -> dict:
    """A GEMV's cycles per part: one pass on all V x H tiles in lock-step, then the tree's depth."""
    if min(K, N, R, C) < 1:
        raise ValueError(f"K, N, R, C must be >= 1, got {(K, N, R, C)}")
    V, H = ceilDiv(K, R), ceilDiv(N, C)
    reduction = (V - 1).bit_length() + 1                       # (V - 1).bit_length() = ceil(log2 V)
    if design == "old":
        rows, cols = (K if V == 1 else R), (N if H == 1 else C)
        return dict(load=ceilDiv(8 * rows, PORT_BITS), fire=P + 2, drain=ceilDiv(8 * cols, PORT_BITS),
                    reduction=reduction)
    if design == "new":
        return dict(load=1, fire=P + 1, drain=P, reduction=reduction)
    raise ValueError(f"no design {design!r}")


def latencyParts(build: dict) -> dict:
    """A build's critical path by part (cycles); the chain must start at 0 and add up to T."""
    name = f"{build['config']} {build['K']}x{build['N']}"
    parts = dict.fromkeys(LAT_PARTS, 0)
    for kind, cycles in build["by_kind"].items():
        if kind == "origin":
            if cycles:
                raise ValueError(f"{name}: the chain starts at {cycles}, not 0")
            continue
        if kind not in KIND_PART:
            raise ValueError(f"{name}: unknown kind {kind!r}")
        parts[KIND_PART[kind]] += cycles
    if sum(parts.values()) != build["T"]:
        raise ValueError(f"{name}: the parts add up to {sum(parts.values())}, T is {build['T']}")
    return parts


def areaParts(priced: dict, vtr: dict, name: str | None = None) -> dict:
    """A build's area by part (grid cells), checked against the priced total and VPR's counts. The priced and VTR
    columns are the same in the FC and the attention tables; name labels the errors (default: an FC build's)."""
    name = name or f"{priced['config']} {priced['K']}x{priced['N']}"
    tilesMwta, totalMwta = int(priced["area_wc_mwta"]), int(priced["area_total_mwta"])
    if tilesMwta % CELL_MWTA:
        raise ValueError(f"{name}: the crossbar tiles are not a whole number of cells ({tilesMwta} MWTA)")
    parts = dict(DPE=tilesMwta // CELL_MWTA, CLB=int(priced["clb_count"]), BRAM=BRAM_CELLS * int(priced["mem_blocks"]))
    if sum(parts.values()) * CELL_MWTA != totalMwta:
        raise ValueError(f"{name}: the parts are {sum(parts.values())} cells, the priced total {totalMwta / CELL_MWTA}")
    counts = (int(priced["wc_vtr"]), int(priced["clb_count"]), int(priced["mem_blocks"]))
    if counts != (int(vtr["wc"]), int(vtr["clb"]), int(vtr["memory"])):
        raise ValueError(f"{name}: crossbars / CLB / memory {counts} differ from the VTR table")
    return parts


def shares(parts: dict) -> dict:
    total = sum(parts.values())
    if total <= 0 or min(parts.values()) < 0:
        raise ValueError(f"no shares of {parts}")
    return {k: 100.0 * v / total for k, v in parts.items()}


def checkBuilds(priced: list, vtr: list, paths: list, design: str) -> list:
    """Join the three tables of a design per build and check each: VTR counts, area total, T, and the closed form."""
    vtrBy = {(r["config"], int(r["K"]), int(r["N"])): r for r in vtr}
    pathBy = {(b["config"], b["K"], b["N"]): b for b in paths if b["family"] == "fc"}
    if len(vtrBy) != len(priced) or len(pathBy) != len(priced):
        raise ValueError(f"builds: {len(priced)} priced, {len(vtrBy)} VTR, {len(pathBy)} traced")
    builds = []
    for p in priced:
        R, C, K, N = int(p["R"]), int(p["C"]), int(p["K"]), int(p["N"])
        key = (p["config"], K, N)
        if key not in vtrBy or key not in pathBy:
            raise ValueError(f"{key}: no VTR row or no critical path")
        path = pathBy[key]
        if path["T"] != int(p["T_cycles"]):
            raise ValueError(f"{key}: the trace's T {path['T']} differs from the priced T_cycles {p['T_cycles']}")
        lat, form = latencyParts(path), closedForm(design, K, N, R, C)
        if lat != form:
            raise ValueError(f"{key}: the trace {lat} differs from the {design} closed form {form}")
        builds.append(dict(config=p["config"], R=R, C=C, K=K, N=N, area=areaParts(p, vtrBy[key]), latency=lat))
    return builds


def load(design: str) -> tuple:
    """A design's three tables: the priced rows, the VTR rows, every build's critical path (dse/stage1/data.py)."""
    def rows(table: str) -> list:
        with open(data.tablePath(table, design), newline="") as f:
            return list(csv.DictReader(f))
    return rows("fc_priced"), rows("fc_vtr"), json.loads(data.criticalPath(design).read_text())["builds"]


def fmt(v: float) -> str:
    return "0" if v == 0 else f"{v:.1f}"


def byConfig(configs) -> list:
    """Configs "RxC" in the order of R, then C."""
    return sorted(configs, key=lambda c: tuple(int(x) for x in c.split("x")))


def pickConfigs(requested: list, available: list) -> list:
    """The configs to print: `all` alone is every available config (ordered by R, then C); otherwise each requested
    config must be available."""
    if not requested:
        raise ValueError("no configs")
    if "all" in requested:
        if len(requested) > 1:
            raise ValueError("`all` stands alone")
        return byConfig(available)
    missing = [c for c in requested if c not in available]
    if missing:
        raise ValueError(f"no FC builds at {', '.join(missing)}; the configs are {', '.join(byConfig(available))}")
    return list(requested)


def cells(build: dict | None) -> list:
    """A build's seven shares as table cells (DPE, CLB, BRAM, load, fire, drain, reduction); "—" with no build."""
    if build is None:
        return ["—"] * (len(AREA_PARTS) + len(LAT_PARTS))
    a, t = shares(build["area"]), shares(build["latency"])
    return [fmt(a[k]) for k in AREA_PARTS] + [fmt(t[k]) for k in LAT_PARTS]


def markdownBoth(builds: dict, configs: list) -> str:
    """The old and the new design side by side: per config and GEMV, the old design's seven cells, then the new's."""
    by = {d: {(b["config"], b["K"], b["N"]): b for b in builds[d]} for d in ("old", "new")}
    present = {c for d in by for c, _, _ in by[d]}
    head = [f"{d} {SHORT[k]}" for d in ("old", "new") for k in AREA_PARTS + LAT_PARTS]
    lines = ["| R×C | GEMV K×N | " + " | ".join(head) + " |", "|---|---|" + "---|" * len(head)]
    for cfg in configs:
        if cfg not in present:
            raise ValueError(f"no FC build at {cfg} in either design")
        for i, (_, K, N) in enumerate(FC_SHAPES):
            row = cells(by["old"].get((cfg, K, N))) + cells(by["new"].get((cfg, K, N)))
            lines.append(f"| {cfg.replace('x', '×') if i == 0 else ''} | {K}×{N} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def markdown(builds: list, configs: list) -> str:
    byKey = {(b["config"], b["K"], b["N"]): b for b in builds}
    # a markdown table has one header row and no merged cells: the group titles head the first column of each group,
    # and the parts follow as a bold first row
    lines = ["| R×C | GEMV K×N | Area breakdown (%) | | | Latency breakdown (%) | | | |",
             "|---|---|---|---|---|---|---|---|---|",
             "| | | **DPE** | **CLB** | **BRAM** | **load** | **fire** | **drain** | **reduction** |"]
    for cfg in configs:
        for i, (_, K, N) in enumerate(FC_SHAPES):
            if (cfg, K, N) not in byKey:
                raise ValueError(f"no FC build {K}x{N} at {cfg}")
            a, t = shares(byKey[(cfg, K, N)]["area"]), shares(byKey[(cfg, K, N)]["latency"])
            lines.append(f"| {cfg.replace('x', '×') if i == 0 else ''} | {K}×{N} | "
                         + " | ".join(fmt(a[k]) for k in AREA_PARTS) + " | "
                         + " | ".join(fmt(t[k]) for k in LAT_PARTS) + " |")
    return "\n".join(lines)


def _self_test() -> None:
    ok = 0

    def rejects(fn, *args, why: str = "") -> None:
        nonlocal ok
        try:
            fn(*args)
        except ValueError as e:
            if why not in str(e):
                raise AssertionError(f"{fn.__name__} rejected for another reason: {e}")
            ok += 1
        else:
            raise AssertionError(f"{fn.__name__} accepted {str(args)[:200]}")

    # 1 the old closed form by hand: the two examples, one tile, the V/H boundaries, 5 bytes per cycle, the tree depth
    assert closedForm("old", 512, 128, 128, 64) == dict(load=26, fire=10, drain=13, reduction=3); ok += 1
    assert closedForm("old", 512, 128, 512, 256) == dict(load=103, fire=10, drain=26, reduction=1); ok += 1
    assert closedForm("old", 128, 64, 128, 64) == dict(load=26, fire=10, drain=13, reduction=1); ok += 1   # K=R, N=C
    assert closedForm("old", 129, 65, 128, 64) == dict(load=26, fire=10, drain=13, reduction=2); ok += 1   # V = H = 2
    assert closedForm("old", 1, 1, 128, 64) == dict(load=1, fire=10, drain=1, reduction=1); ok += 1        # one byte
    assert [closedForm("old", r, 1, 512, 64)["load"] for r in (5, 6, 10, 11)] == [1, 2, 2, 3]; ok += 1     # ceil(8r/40)
    assert [closedForm("old", 128 * v, 1, 128, 64)["reduction"] for v in (1, 2, 3, 4, 5, 16, 17)] == [1, 2, 3, 3, 4, 5, 6]
    ok += 1
    # 2 the new closed form: T = 19 + ceil(log2 V) on every array; the rows and columns do not enter
    assert closedForm("new", 512, 128, 128, 64) == dict(load=1, fire=9, drain=8, reduction=3); ok += 1
    assert sum(closedForm("new", 512, 128, 512, 256).values()) == 19; ok += 1
    assert [sum(closedForm("new", 64 * v, 1, 64, 64).values()) for v in (1, 2, 3, 4, 5, 16, 17)] == \
        [19, 20, 21, 21, 22, 23, 24]; ok += 1
    assert closedForm("new", 1, 1, 512, 256) == closedForm("new", 512, 256, 512, 256); ok += 1           # extent-free
    for design in ("old", "new"):
        for bad in ((0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 0, 1), (1, 1, 1, -1)):
            rejects(closedForm, design, *bad)
    for design in ("", "mid", "NEW", "v2"):
        rejects(closedForm, design, 512, 128, 128, 64, why="no design")
    # 3 the trace's kinds to the parts: the mapping, an absent kind, a late origin, an unknown kind, a short chain
    b = dict(config="128x64", K=512, N=128, T=52,
             by_kind=dict(origin=0, dpe_load=26, dpe_compute=9, dpe_drain=1, logic=3, stream=13))
    assert latencyParts(b) == dict(load=26, fire=10, drain=13, reduction=3); ok += 1
    assert latencyParts(dict(b, T=49, by_kind=dict(dpe_load=26, dpe_compute=9, dpe_drain=1, stream=13)))["reduction"] == 0
    ok += 1
    rejects(latencyParts, dict(b, by_kind=dict(b["by_kind"], origin=1)), why="starts at")
    rejects(latencyParts, dict(b, by_kind=dict(b["by_kind"], untraced=0)), why="unknown kind")
    rejects(latencyParts, dict(b, T=53), why="add up")
    # 4 the area parts: by hand, tiles not whole cells, parts against the total, counts against VPR
    pr = dict(config="128x64", K="512", N="128", area_wc_mwta=str(40 * CELL_MWTA), area_total_mwta=str(45 * CELL_MWTA),
              clb_count="3", mem_blocks="1", wc_vtr="8")
    vt = dict(wc="8", clb="3", memory="1")
    assert areaParts(pr, vt) == dict(DPE=40, CLB=3, BRAM=2); ok += 1
    rejects(areaParts, dict(pr, area_wc_mwta=str(40 * CELL_MWTA + 1), area_total_mwta=str(45 * CELL_MWTA + 1)), vt,
            why="whole number")
    rejects(areaParts, dict(pr, area_total_mwta=str(46 * CELL_MWTA)), vt, why="priced total")
    for field, value in (("clb", "4"), ("memory", "0"), ("wc", "16")):
        rejects(areaParts, pr, dict(vt, **{field: value}), why="VTR table")
    # 5 the shares and the cell format
    assert shares(dict(a=1, b=0, c=3)) == dict(a=25.0, b=0.0, c=75.0); ok += 1
    for bad in (dict(a=0, b=0), dict(a=-1, b=2), {}):
        rejects(shares, bad)
    assert (fmt(0), fmt(0.0), fmt(5), fmt(61.31)) == ("0", "0", "5.0", "61.3"); ok += 1
    # 5b the config choice: `all` alone, ordered by R then C (1024 after 512, 64 before 128); unknown, mixed, none
    avail = ["512x64", "1024x64", "64x64", "128x128", "128x64"]
    assert pickConfigs(["all"], avail) == ["64x64", "128x64", "128x128", "512x64", "1024x64"]; ok += 1
    assert pickConfigs(["512x64", "64x64"], avail) == ["512x64", "64x64"]; ok += 1        # the order asked for
    rejects(pickConfigs, ["all", "64x64"], avail, why="stands alone")
    rejects(pickConfigs, ["99x99"], avail, why="99x99")
    rejects(pickConfigs, [], avail, why="no configs")
    assert cells(None) == ["—"] * 7; ok += 1
    # 6 the real data of both designs: every build passes every check; every split adds up to 100 %; one row of each
    #   table by hand (old 128x64 512x128: cycles 26 / 10 / 13 / 3 of 52, cells 40 / 3 / 2 of 45; new: cycles
    #   1 / 9 / 8 / 3 of 21, cells 48 / 74 / 0 of 122); the new FC builds have no BRAM
    tables = {d: load(d) for d in ("old", "new")}
    builds = {d: checkBuilds(*tables[d], d) for d in tables}
    assert (len(builds["old"]), len({b["config"] for b in builds["old"]})) == (48, 12); ok += 1
    assert (len(builds["new"]), len({b["config"] for b in builds["new"]})) == (36, 9); ok += 1
    assert all(abs(sum(shares(b[k]).values()) - 100.0) < 1e-9 for d in builds for b in builds[d]
               for k in ("area", "latency")); ok += 1
    assert all(b["area"]["BRAM"] == 0 for b in builds["new"]); ok += 1
    for d, row in (("old", "| 128×64 | 512×128 | 88.9 | 6.7 | 4.4 | 50.0 | 19.2 | 25.0 | 5.8 |"),
                   ("new", "| 128×64 | 512×128 | 39.3 | 60.7 | 0 | 4.8 | 42.9 | 38.1 | 14.3 |")):
        t = markdown(builds[d], list(DEFAULT_CONFIGS)).splitlines()
        assert len(t) == 3 + 2 * len(FC_SHAPES) and t[3] == row, (d, t[3]); ok += 1
        assert [c.count("|") for c in t[:3]] == [10, 10, 10]; ok += 1                    # 9 cells in every row
    rejects(markdown, builds["old"], ["64x64"], why="no FC build")                       # 64x64 is new only
    # 6b side by side over every config of either design (13): each row is the old table's cells, then the new
    #   table's, the same cells as the single tables; "—" on the side without the config (64x64 old, 1024x256 new)
    union = byConfig({b["config"] for d in builds for b in builds[d]})
    both = markdownBoth(builds, union).splitlines()
    assert len(union) == 13 and len(both) == 2 + 13 * len(FC_SHAPES) and both[0].count("|") == 17; ok += 1
    split = lambda r: [c.strip() for c in r.strip().strip("|").split("|")]                # noqa: E731
    single = {d: {split(r)[1]: split(r) for r in markdown(builds[d], ["128x64"]).splitlines()[3:]} for d in builds}
    row = split(next(r for r in both if r.startswith("| 128×64 | 512×128 |")))
    assert len(row) == 16 and row[2:9] == single["old"]["512×128"][2:] and row[9:] == single["new"]["512×128"][2:]
    ok += 1
    r64 = split(next(r for r in both if r.startswith("| 64×64 |")))
    r1024 = split(next(r for r in both if r.startswith("| 1024×256 |")))
    assert r64[2:9] == ["—"] * 7 and "—" not in r64[9:] and r1024[9:] == ["—"] * 7 and "—" not in r1024[2:9]; ok += 1
    rejects(markdownBoth, builds, ["99x99"], why="either design")
    # 7 a design's tables checked against the other design's closed form are rejected, both ways
    rejects(checkBuilds, *tables["new"], "old", why="old closed form")
    rejects(checkBuilds, *tables["old"], "new", why="new closed form")
    # 8 planted faults in the real tables, each caught by its own check: a trace one load cycle longer whose chain and
    #   priced T agree with it (only the closed form can tell), a priced T one off, a VTR row missing, a CLB count off
    for d in ("old", "new"):
        priced, vtr, paths = tables[d]
        badPaths, badPriced = copy.deepcopy(paths), copy.deepcopy(priced)
        fc0 = next(x for x in badPaths if x["family"] == "fc")
        fc0["by_kind"]["dpe_load"] += 1
        fc0["T"] += 1
        next(p for p in badPriced if (p["config"], int(p["K"]), int(p["N"])) == (fc0["config"], fc0["K"], fc0["N"])
             )["T_cycles"] = str(fc0["T"])
        rejects(checkBuilds, badPriced, vtr, badPaths, d, why="closed form")
        badPriced = copy.deepcopy(priced)
        badPriced[0]["T_cycles"] = str(int(badPriced[0]["T_cycles"]) + 1)
        rejects(checkBuilds, badPriced, vtr, paths, d, why="priced T_cycles")
        rejects(checkBuilds, priced, vtr[1:], paths, d, why="builds:")
        badVtr = copy.deepcopy(vtr)
        badVtr[0]["clb"] = str(int(badVtr[0]["clb"]) + 1)
        rejects(checkBuilds, priced, badVtr, paths, d, why="VTR table")
    print(f"fc_breakdown self-test: ALL PASS ({ok} checks)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("configs", nargs="*", default=list(DEFAULT_CONFIGS),
                    help="crossbar configs, e.g. 128x64, or all (default: 128x64 512x256)")
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--old", dest="design", action="store_const", const="old",
                       help="the old design: the 40-bit port (dse/results/stage1/old/)")
    which.add_argument("--new", dest="design", action="store_const", const="new",
                       help="the new design: R bits in, C bits out per cycle (dse/results/stage1/new/)")
    which.add_argument("--both", dest="design", action="store_const", const="both",
                       help="the old and the new design side by side in one table")
    which.add_argument("--self-test", dest="design", action="store_const", const="self-test")
    a = ap.parse_args()
    if a.design == "self-test":
        _self_test()
        return 0
    designs = ("old", "new") if a.design == "both" else (a.design,)
    builds = {}
    for d in designs:
        try:
            builds[d] = checkBuilds(*load(d), d)
        except FileNotFoundError as e:
            hint = " (python3 dse/stage1/data.py --extract-old writes it from git)" if d == "old" else ""
            raise SystemExit(f"{e}{hint}")
        except ValueError as e:
            raise SystemExit(str(e))
    try:
        configs = pickConfigs(a.configs, {b["config"] for d in designs for b in builds[d]})
    except ValueError as e:
        raise SystemExit(f"{a.design}: {e}")
    print(TITLE[a.design] + "\n")
    print(markdownBoth(builds, configs) if a.design == "both" else markdown(builds[a.design], configs))
    print("\n" + NOTE[a.design])                   # a blank line: GFM would read a line right under a table as a row
    return 0


if __name__ == "__main__":
    sys.exit(main())
