#!/usr/bin/env python3
"""breakdown.py — what the area, the energy and the cycles of each crossbar config are made of (dse/stage1/docs/experiment.md
§9; the (b) and (c) panels of the per-family figures). Per family and config:

  area_split     the DPE tiles, the CLBs and the memory blocks, from the VPR counts (grid cells: a crossbar tile is
                 the arch XML's wc footprint, a memory block 2 cells, a CLB 1)
  energy_split   the simulator's energy ledger priced by sim/legacy/platform/prices.py: the DPE passes (the array, the
                 ACAM, the DPE's own buffers), the CLB adds and compares, the block-RAM port traffic of the passes, and
                 the memory bytes of the FIFOs and buffers
  the means over the family's workloads of the crossbar count, the CLB count, the cycles, Fmax, the pass count and
  the mean price paid per pass (the full-array price beside it), and for attention the share of a conversion
  crossbar's cells in use (I x I of R x C) and the cycle at which the projections end (from the Report's events)

How a split is summarized over a family's shapes (user, 2026-10-27, "always use geomean"): both families take the
geometric mean of each part's share over the shapes, scaled so the parts sum to 100 %. A part that is 0 on a shape
(FC's memory blocks everywhere, its CLB adds where V = 1) has a geometric mean of 0; the split then records on how many
shapes it is absent (`absent`) and its geometric mean over the shapes where it is present (`present`). Until
2026-10-27 FC took the share of the total summed over its 4 shapes. The figures' bar heights are the G ratios
(`x_lowest`: a config's G_A, G_E and G_D over the lowest config's, from dse/stage1/rank.py's adp/latency_area.json, written
before this script in run_all.sh), so the lowest bar is 1.
  resources      (user, 2026-10-27) the geometric mean over the shapes of VPR's CLB, crossbar (DPE) and memory-block
                 (BRAM) counts, 0 where a count is 0 on some shape (`absent` counts those shapes)
Inputs: dse/stage1/data.py (the priced attention builds and FC rows of the design space, dse/space.py), adp/latency_area.json.
Usage: python3 dse/stage1/breakdown.py          # dse/results/stage1/breakdown.json; the split tables and the means on stdout
       python3 dse/stage1/breakdown.py --self-test
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sim"))
from dse.stage1 import data  # noqa: E402
from dse.space import CONFIGS, SHAPES  # noqa: E402


_ROW_NE: dict = {}


def rowNE() -> dict:
    """{(n, d_model, d, R, C): N_E} of the priced table's rows: each build is traced at the mapping its VTR line
    was synthesized with (the 2026-10-16 run's lines carry 2d, the sweep's d); a build without a row takes the default."""
    if not _ROW_NE:
        for r in data.attentionRows():
            _ROW_NE[(int(r["n"]), int(r["d_model"]), int(r["d"]), int(r["R"]), int(r["C"]))] = int(r["N_E"])
    return _ROW_NE
from legacy.platform.breakdown import areaByComponent, projectionEnd  # noqa: E402
from legacy.core.engine import run  # noqa: E402
from legacy.platform import prices  # noqa: E402
from legacy.platform.platform import Platform  # noqa: E402
from legacy.models.attentionHead import attentionHead, headParams  # noqa: E402

RESULTS = data.RESULTS
AREA_PARTS = ("dpe", "clb", "mem")
ENERGY_PARTS = ("dpe", "clb", "traffic", "mem")


def num(r: dict, key: str) -> float:
    """A row's number; a term a family does not have (FC has no compares, no e_mem_pj) is 0."""
    v = r.get(key, 0)
    return float(v) if v not in ("", None) else 0.0


def geomean(xs: list) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def summarize(parts: list) -> dict:
    """parts: one {part: amount} per shape -> {part: share} over the family: the geometric mean of each part's share
    over the shapes, scaled so the parts sum to 1 (user, 2026-10-27). A part that is 0 on some shape gets 0; `absent`
    counts those shapes and `present` is its geometric mean over the others. Plus how it was done and the shape count."""
    if not parts:
        raise ValueError("no shapes")
    keys = list(parts[0])
    shares = {k: [p[k] / sum(p.values()) for p in parts] for k in keys}
    raw = {k: (geomean(xs) if min(xs) > 0 else 0.0) for k, xs in shares.items()}
    total = sum(raw.values())
    if total <= 0:
        raise ValueError("every part is 0 on some shape: nothing to scale")
    absent = {k: sum(1 for x in xs if x <= 0) for k, xs in shares.items() if min(xs) <= 0}
    present = {k: geomean([x for x in shares[k] if x > 0]) for k in absent if any(x > 0 for x in shares[k])}
    return dict({k: v / total for k, v in raw.items()}, method="geometric mean of each share over the shapes, scaled "
                "to 100 %", shapes=len(parts), absent=absent, present=present)


def areaSplit(rs: list, R: int, C: int) -> dict:
    """The DPE tiles, the CLBs and the memory blocks of each build, in grid cells (areaByComponent)."""
    cells = [areaByComponent(int(r["clb_count"]), int(r["wc_vtr"]), int(r["mem_blocks"]), R, C)["cells"] for r in rs]
    return summarize([dict(dpe=c["xbar"], clb=c["clb"], mem=c["mem"]) for c in cells])


def energySplit(rs: list) -> dict:
    """The DPE passes, the CLB adds + compares, the block-RAM port traffic of the passes, the memory bytes."""
    return summarize([dict(dpe=num(r, "e_pass_pj"), clb=num(r, "e_adds_pj") + num(r, "e_cmp_pj"),
                           traffic=num(r, "e_traffic_pj"), mem=num(r, "e_mem_pj") + num(r, "e_ser_pj")) for r in rs])


RESOURCES = (("clb", "clb_count"), ("dpe", "wc_vtr"), ("bram", "mem_blocks"))      # VPR's counts per build


def geoCount(xs: list) -> tuple:
    """(the geometric mean of the counts, how many are 0): 0 when any count is 0, the rule of the splits."""
    if not xs:
        raise ValueError("no counts")
    if min(xs) < 0:
        raise ValueError(f"a negative count in {xs}")
    zeros = sum(1 for x in xs if x == 0)
    return (0.0 if zeros else geomean(xs)), zeros


def resources(rs: list) -> dict:
    """A config's builds -> the geometric mean over the shapes of the CLBs, the crossbars (DPEs) and the memory blocks
    (BRAMs); `absent`: on how many shapes a kind is 0."""
    out, absent = {}, {}
    for k, col in RESOURCES:
        out[k], absent[k] = geoCount([int(r[col]) for r in rs])
    return dict(out, absent={k: m for k, m in absent.items() if m}, shapes=len(rs))


def gRatios() -> dict:
    """{family: {config: {area, energy, latency}}}: each config's G_A, G_E and G_D over the lowest config's
    (dse/stage1/rank.py's adp/latency_area.json): the bar heights of the split figures, the lowest config 1."""
    la = json.loads((RESULTS / "adp" / "latency_area.json").read_text())
    out = {}
    for fam in ("fc", "attention"):
        cs = la[fam]["configs"]
        lo = {k: min(c[k] for c in cs) for k in ("G_A", "G_E", "G_D")}
        out[fam] = {c["config"]: dict(area=c["G_A"] / lo["G_A"], energy=c["G_E"] / lo["G_E"],
                                      latency=c["G_D"] / lo["G_D"]) for c in cs}
    return out


def projectionsEnd(n: int, dm: int, d: int, R: int, C: int) -> tuple:
    """(cycles, the cycle at which the last projection output leaves the GEMMs) of one attention build."""
    g, parts = attentionHead(headParams(n, dm, d, R, C, N_E=rowNE().get((n, dm, d, R, C))), withValues=False)   # the row's own mapping
    rep = run(g)
    return parts["ctrl"].done - parts["ctrl"].tStart, projectionEnd(rep)


def perConfig(rows: list, family: str) -> dict:
    out = {}
    xl = gRatios()[family]
    for R, C in CONFIGS:
        cfg = f"{R}x{C}"
        rs = [r for r in rows if r["config"] == cfg]
        if not rs:
            raise SystemExit(f"{family}: no rows for {cfg}")
        p = Platform("nl_dpe", rows=R, cols=C)
        mean = lambda fn: st.mean(fn(r) for r in rs)           # noqa: E731
        o = dict(crossbars=mean(lambda r: int(r["wc_vtr"])), tile_cells=areaByComponent(0, 1, 0, R, C)["tile_cells"],
                 clb_count=mean(lambda r: int(r["clb_count"])), cycles=mean(lambda r: int(r["T_cycles"])),
                 fmax_mhz=mean(lambda r: float(r["fmax_mhz"])), passes=mean(lambda r: int(r["passes"])),
                 pass_price_pj=mean(lambda r: num(r, "e_pass_pj") / int(r["passes"])),      # paid, the rows in use read
                 pass_price_full_pj=prices.passEnergyPj(p)["total"],                          # every row read
                 area_split=areaSplit(rs, R, C), energy_split=energySplit(rs), x_lowest=xl[cfg],
                 resources=resources(rs))
        if family == "attention":
            I = min(R, C)
            o["used_cells"] = I * I / (R * C)
        out[cfg] = o
    return out


def printSplit(res: dict, family: str, key: str, parts: tuple) -> None:
    method = res[family]["128x64"][key]["method"]
    what = key.split("_")[0]
    print(f"== {family} {what} split per config, % ({method}); the bar: {what} x the lowest config")
    print("  " + f"{'R x C':9s}" + "".join(f"{p:>9s}" for p in parts) + f"{'x lowest':>10s}")
    for cfg, o in res[family].items():
        s = o[key]
        note = "".join(f"  {p}: 0 on {m} of {s['shapes']} shapes"
                       + (f" ({100 * s['present'][p]:.1f} % where present)" if p in s["present"] else "")
                       for p, m in s["absent"].items())
        print("  " + f"{cfg:9s}" + "".join(f"{100 * s[p]:9.1f}" for p in parts) + f"{o['x_lowest'][what]:10.2f}" + note)


def selfTest() -> int:
    """summarize and geoCount on adversarial inputs, then the resources against the priced rows recomputed here."""
    n = 0
    same = summarize([dict(a=1.0, b=3.0)] * 3)                          # equal shares stay, nothing absent
    assert abs(same["a"] - .25) < 1e-12 and abs(same["b"] - .75) < 1e-12 and same["absent"] == {}; n += 1
    one = summarize([dict(a=1.0, b=1.0), dict(a=0.0, b=2.0)])          # a part absent once: 0, the rest scaled to 1
    assert one["a"] == 0.0 and abs(one["b"] - 1) < 1e-12 and one["absent"] == {"a": 1} and abs(one["present"]["a"] - .5) < 1e-12
    n += 1
    never = summarize([dict(a=0.0, b=5.0)] * 2)                         # never present: no `present`
    assert never["a"] == 0.0 and never["absent"] == {"a": 2} and never["present"] == {}; n += 1
    even = summarize([dict(a=1.0, b=4.0), dict(a=4.0, b=1.0)])         # equal geometric means split evenly
    assert abs(even["a"] - .5) < 1e-12 and abs(even["b"] - .5) < 1e-12; n += 1
    for bad in (lambda: summarize([dict(a=0.0, b=1.0), dict(a=1.0, b=0.0)]), lambda: summarize([])):
        try:
            bad()
        except ValueError:
            n += 1
        else:
            raise AssertionError("summarize accepted a split with nothing to scale")
    for xs, want in (([4, 1], 2.0), ([7], 7.0)):                       # exp(log x) is x only to rounding
        v, z = geoCount(xs)
        assert abs(v - want) < 1e-12 * want and z == 0, (xs, v, z)
        n += 1
    assert geoCount([0, 0, 0]) == (0.0, 3) and geoCount([5, 0, 20]) == (0.0, 1); n += 1
    big = geoCount([10 ** 6, 10 ** 6, 10 ** 6])                          # no overflow on large counts
    assert abs(big[0] / 10 ** 6 - 1) < 1e-12 and big[1] == 0; n += 1
    for bad in ([], [3, -1]):
        try:
            geoCount(bad)
        except ValueError:
            n += 1
        else:
            raise AssertionError(f"geoCount accepted {bad}")
    for family, rows in (("fc", data.fcRows()), ("attention", data.attentionRows())):  # the data: an independent pass
        for R, C in CONFIGS:
            rs = [r for r in rows if r["config"] == f"{R}x{C}"]
            got = resources(rs)
            for k, col in RESOURCES:
                xs = [int(r[col]) for r in rs]
                want = 0.0 if 0 in xs else math.prod(xs) ** (1 / len(xs))
                assert abs(got[k] - want) <= 1e-9 * max(1.0, want), (family, R, C, k, got[k], want)
                assert got["absent"].get(k, 0) == xs.count(0), (family, R, C, k)
                n += 1
    print(f"breakdown self-test: ALL PASS ({n} checks)")
    return 0


def main() -> int:
    if "--self-test" in sys.argv[1:]:
        return selfTest()
    res = dict(fc=perConfig(data.fcRows(), "fc"), attention=perConfig(data.attentionRows(), "attention"),
               projections=[])
    for name, n, dm, d in SHAPES:
        for R, C in CONFIGS:
            T, end = projectionsEnd(n, dm, d, R, C)
            res["projections"].append(dict(shape=name, n=n, d_model=dm, config=f"{R}x{C}", cycles=T, end=end))
    shares = [p["end"] / p["cycles"] for p in res["projections"]]        # from the simulator's events, no closed form
    res["projection_share"] = dict(median=st.median(shares), min=min(shares), max=max(shares))
    (RESULTS / "breakdown.json").write_text(json.dumps(res, indent=1) + "\n")
    for family in ("fc", "attention"):
        printSplit(res, family, "area_split", AREA_PARTS)
        printSplit(res, family, "energy_split", ENERGY_PARTS)
        print(f"== {family}: means over the workloads")
        print("  config    xbars cells    CLBs   cycles   Fmax   passes  pJ/pass  (full array)")
        for cfg, o in res[family].items():
            print(f"  {cfg:9s} {o['crossbars']:5.0f} {o['tile_cells']:5d} {o['clb_count']:7.0f} {o['cycles']:8.0f} "
                  f"{o['fmax_mhz']:6.1f} {o['passes']:8.0f} {o['pass_price_pj']:8.2f}  ({o['pass_price_full_pj']:7.2f})")
    ps = res["projection_share"]
    print(f"attention: projections end at {100*ps['median']:.0f} % of the cycles (median; {100*ps['min']:.0f}-"
          f"{100*ps['max']:.0f} %) -> {RESULTS / 'breakdown.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
