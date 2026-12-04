#!/usr/bin/env python3
"""head_sweep.py — the head with the output projection at each point of the sweep and each n (exp.md sections 3, 4).
A row is (head, crossbar size, d_model, n): for each d_model the DSP-only head, then the Hybrid and DPE-based heads at
each of the 6 crossbars, at the 5 values of n (6 x 13 x 5 = 390 rows).
Tiles and Fmax: the VTR build of the point at n = 2048 (results/attention_o_n2048.csv, scripts/collect.py); they hold
at each n (D22). The Fmax of a point is the mean of its seeds (D17; D24 and D27 for a failed seed that the plan
accepts). Cycles at each n: the cycle model scripts/dsp_cycles.py (Hybrid; DSP-only at its 128x64 tiling, D3) and the
record of the legacy simulator (DPE-based, work/runs/dpe/<RxC>/attention_o_<shape>/result.json).
ADP = tiles x cycles / Fmax (tile·µs). Gain (exp.md section 4): the ADP of the DSP-only head at the same d_model and n
over the ADP of the head; it is the throughput per area of the head over that of the DSP-only head, and above 1 the
head is better. Gain = area part x time part: area_gain = DSP-only tiles / tiles, time_gain = DSP-only µs / µs.
DIMM share: the FLOPs of the DIMMs over the FLOPs of the head, in percent. Compute density (D30): the FLOPs of one
inference x the throughput per area, in MFLOP/s per tile.
Seed range (R1): gain_hi is the gain from the highest seed Fmax of the head and the lowest of the DSP-only head (the
seeds that favor the head most); gain_lo the opposite.
A row with no ADP has the status that says why: running (the build has no Fmax yet), unavailable (no valid Fmax), no
cycles (a DPE-based point with no record of the simulator). A point with an Fmax but fewer than 3 seeds done has
the status running and a note: its values change when the build ends.

  head_sweep.py [--csv results/attention_sweep.csv]
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent     # dsp_study/
sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dsp_cycles  # noqa: E402
import status  # noqa: E402

BUILDS = STUDY / "results" / "attention_o_n2048.csv"
RUNS = STUDY / "work" / "runs"
SEQ = status.NS
DMODEL = status.DMS
D = status.D
SIZES = status.SIZES                               # 64x64, 128x64, 256x64, 512x64, 512x128, 512x256
NO_XBAR = "none"                                   # the crossbar column of the DSP-only head (scripts/collect.py)
REF_TILING = "128x64"                              # the tiling of the DSP-only head (D3)
DSP, HYB, DPE = "DSP-only", "Hybrid", "DPE-based"
SERIES = ((DSP, NO_XBAR),) + tuple((h, s) for s in SIZES for h in (HYB, DPE))    # the 13 heads of one d_model
SOURCE = {DSP: "cycle model scripts/dsp_cycles.py", HYB: "cycle model scripts/dsp_cycles.py",
          DPE: "legacy simulator (sim/legacy head model and the output stage)"}
COLS = ["head", "dpe_size", "n", "d_model", "d", "dimm_share", "status", "seeds_done", "tiles", "fmax_mhz",
        "cycles", "cycles_source", "us", "adp_tiles_us", "inf_s_tile", "mflop_s_tile", "gain", "gain_lo", "gain_hi",
        "area_gain", "time_gain", "note"]


def flops(n: int, dm: int, d: int) -> dict:
    """The FLOPs of one head of textbook attention (a MAC = 2 FLOPs): the two DIMMs (QK^T, PV) and the four
    weight-static projections (Q, K, V and the output projection). The softmax has no MAC."""
    if min(n, dm, d) <= 0:
        raise ValueError(f"no head with n {n}, d_model {dm}, d_head {d}")
    return dict(dimm=4 * n * n * d, proj=8 * n * dm * d)


def dimm_share(n: int, dm: int, d: int = D) -> float:
    """The share of the two DIMMs in the FLOPs of the head, in percent. It is 100 n / (n + 2 d_model)."""
    f = flops(n, dm, d)
    return 100.0 * f["dimm"] / (f["dimm"] + f["proj"])


def per_area(adp):
    """The throughput per area of a point, in inferences per second for each tile: 10^6 / ADP, with the ADP in
    tile·µs. One inference is one pass of the head over its n tokens. None for a point with no ADP."""
    if adp is None:
        return None
    if not 0 < adp < float("inf"):                 # also refuses NaN
        raise ValueError(f"no throughput for an ADP of {adp}")
    return 1e6 / adp


def density(n: int, dm: int, per: float | None, d: int = D):
    """The compute density of a point (D30): the FLOPs of one inference x its throughput per area (inference/s/tile),
    in MFLOP/s per tile. None for a point with no throughput."""
    if per is None:
        return None
    if not 0 < per < float("inf"):                 # also refuses NaN
        raise ValueError(f"no compute density for a throughput per area of {per}")
    f = flops(n, dm, d)
    return (f["dimm"] + f["proj"]) * per / 1e6


def adp(tiles, cycles, fmax):
    """tiles x cycles / Fmax in tile·µs (Fmax in MHz); None when a value is missing."""
    if tiles is None or cycles is None or fmax is None:
        return None
    if tiles <= 0 or cycles <= 0 or not 0 < fmax < float("inf"):
        raise ValueError(f"no ADP from tiles {tiles}, cycles {cycles}, Fmax {fmax}")
    return tiles * cycles / fmax


def builds(path: Path = BUILDS) -> dict:
    """The points of the builds file: (head, crossbar size, d_model) -> tiles, Fmax (the mean), its lowest and
    highest seed, the seeds done and the note. The mean must be the mean of the seed values."""
    out = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            key = (r["head"], r["dpe_size"], int(r["d_model"]))
            if key in out:
                raise ValueError(f"{path}: two rows for {key}")
            if int(r["n"]) != status.BUILD_NS[0]:
                raise ValueError(f"{path}: {key} is a build at n = {r['n']}, the plan builds at {status.BUILD_NS[0]}")
            num = lambda k, f=float: f(r[k]) if r.get(k, "") != "" else None         # noqa: E731
            each = [float(x) for x in r["fmax_seed_mhz"].split()]
            fmax = num("fmax_mhz")
            if (fmax is None) != (not each):
                raise ValueError(f"{path}: {key} has the Fmax {fmax} and the seed values {each}")
            if each:
                if any(not 0 < x < float("inf") for x in each):
                    raise ValueError(f"{path}: {key} has a seed Fmax {each}")
                if abs(sum(each) / len(each) - fmax) > 0.002:
                    raise ValueError(f"{path}: the Fmax of {key} is not the mean of its seeds ({fmax}, {each})")
                if (num("fmax_min_mhz"), num("fmax_max_mhz")) != (min(each), max(each)):
                    raise ValueError(f"{path}: the lowest and highest seed Fmax of {key} are not those of {each}")
            tiles = num("tiles", int)
            if tiles is not None and tiles <= 0:
                raise ValueError(f"{path}: tiles {tiles} for {key}")
            out[key] = dict(tiles=tiles, fmax=fmax, fmax_lo=min(each) if each else None,
                            fmax_hi=max(each) if each else None, done=int(r["done"]), note=r["note"])
    return out


def dpe_cycles(runs: Path = RUNS) -> dict:
    """The records of the legacy simulator: (crossbar size, n, d_model) -> cycles of the DPE-based head."""
    out = {}
    for size in SIZES:
        for f in sorted((runs / "dpe" / size).glob("attention_o_*/result.json")):
            r = json.loads(f.read_text())
            sh, sim = (r.get("shape") or {}).get("shape") or {}, r.get("sim") or {}
            if sh.get("d") == D and sim.get("ok") and sim.get("cycles"):
                out[(size, sh["n"], sh["d_model"])] = sim["cycles"]
    return out


@functools.lru_cache(maxsize=None)
def model_cycles(variant: str, n: int, dm: int, R: int, C: int) -> int:
    """The cycle model (it steps the core's sequencer one cycle at a time: about 1 s at n = 2048), one time each."""
    return dsp_cycles.cycles_o(variant, n, dm, D, R, C)["cycles"]


def cycles(head: str, size: str, n: int, dm: int, dpe: dict):
    """The cycles of one head at one n: the record of the simulator (DPE-based; None with no record) or the model."""
    if head == DPE:
        return dpe.get((size, n, dm))
    R, C = (int(x) for x in (REF_TILING if head == DSP else size).split("x"))
    return model_cycles("dsp" if head == DSP else "hybrid", n, dm, R, C)


def points(b: dict, dpe: dict) -> list:
    """The rows: for each d_model and n, the DSP-only head, then the Hybrid and DPE-based heads at each crossbar."""
    rows, full = [], len(status.SEEDS)
    for dm in DMODEL:
        for n in SEQ:
            ref = None
            for head, size in SERIES:
                p = b.get((head, size, dm))
                if p is None:
                    raise ValueError(f"the builds file has no row for {head} {size} d_model {dm}")
                c = cycles(head, size, n, dm, dpe)
                a, best, worst = (adp(p["tiles"], c, f) for f in (p["fmax"], p["fmax_hi"], p["fmax_lo"]))
                us = c / p["fmax"] if c is not None and p["fmax"] else None
                if head == DSP:
                    ref = dict(adp=a, best=best, worst=worst, done=p["done"], tiles=p["tiles"], us=us)
                both = a is not None and ref["adp"] is not None
                if p["fmax"] is None:
                    st, note = ("running", "the build runs") if p["done"] < full else ("unavailable", "no valid Fmax")
                elif c is None:
                    st, note = "no cycles", "no record of the legacy simulator at this point"
                elif p["done"] < full or ref["done"] < full:
                    st, note = "running", "a seed of this point or of its DSP-only reference runs: the values change"
                else:
                    st, note = "ok", ""
                if p["note"]:
                    note = "; ".join(x for x in (note, p["note"]) if x)
                rows.append(dict(head=head, dpe_size=size, n=n, d_model=dm, d=D, dimm_share=dimm_share(n, dm),
                                 status=st, seeds_done=p["done"],
                                 tiles=p["tiles"], fmax_mhz=p["fmax"], cycles=c, cycles_source=SOURCE[head],
                                 us=us, adp_tiles_us=a, inf_s_tile=per_area(a),
                                 mflop_s_tile=density(n, dm, per_area(a)),
                                 gain=ref["adp"] / a if both else None,
                                 gain_lo=ref["best"] / worst if both else None,       # the seeds against the head
                                 gain_hi=ref["worst"] / best if both else None,       # the seeds that favor the head
                                 area_gain=ref["tiles"] / p["tiles"] if both else None,
                                 time_gain=ref["us"] / us if both else None,
                                 note=note))
    return rows


def break_even(xs: list, gains: list):
    """The d_model where a head becomes better than the DSP-only head: the first x where the gain rises through 1,
    by linear interpolation of log(gain) between the two sweep values on each side. "below": the gain is 1 or more
    already at the first x (the sweep has no x where the head starts to be better); "never": no rise through 1; None: a
    gain is missing (a gap can hide the crossing). xs must rise; each gain must be a number above 0. In the sweep the
    gain rises with d_model in each series (exp.md section 10), so one rise is the only one."""
    if any(g is None for g in gains):
        return None
    if len(xs) != len(gains) or len(xs) < 2 or any(b <= a for a, b in zip(xs, xs[1:])):
        raise ValueError(f"no curve from xs {xs} and gains {gains}")
    for g in gains:
        if not 0 < g < float("inf"):               # also refuses NaN
            raise ValueError(f"a gain of {g}")
    if gains[0] >= 1:
        return "below"
    for (x0, a), (x1, b) in zip(zip(xs, gains), zip(xs[1:], gains[1:])):
        if a < 1 <= b:
            return x0 + (x1 - x0) * -math.log(a) / (math.log(b) - math.log(a))
    return "never"


def pair(a: dict, b: dict):
    """The ADP of row a over the ADP of row b, as area x cycles x clock (exp.md section 4, D34): area = tiles a / tiles
    b, cycles = cycles a / cycles b, clock = Fmax b / Fmax a, total = their product. None when a value is missing."""
    if any(r[k] is None for r in (a, b) for k in ("tiles", "cycles", "fmax_mhz")):
        return None
    f = dict(area=a["tiles"] / b["tiles"], cycles=a["cycles"] / b["cycles"], clock=b["fmax_mhz"] / a["fmax_mhz"])
    return dict(f, total=f["area"] * f["cycles"] * f["clock"])


def effects(rows: list) -> list:
    """The projection effect and the core effect of the gain of the DPE-based head (exp.md section 4, D34), for each
    crossbar, d_model and n: proj = DSP-only over Hybrid R x 64 (only the projections differ), core = Hybrid R x 64
    over DPE-based R x C (the attention core differs), each a dict of area, cycles, clock and total, or None with a
    missing value. gain = proj total x core total = the gain of the point. A head missing from rows stops the
    function, and so does a crossbar with no R x 64 crossbar in the plan."""
    at = {(r["head"], r["dpe_size"], r["d_model"], r["n"]): r for r in rows}
    out = []
    for size in SIZES:
        base = size.split("x")[0] + "x64"          # the crossbar with the same R and C = 64
        if base not in SIZES:
            raise ValueError(f"no crossbar {base} for the projection effect at {size}")
        for dm in DMODEL:
            for n in SEQ:
                chain = ((DSP, NO_XBAR), (HYB, base), (DPE, size))
                missing = [k for k in chain if (k[0], k[1], dm, n) not in at]
                if missing:
                    raise ValueError(f"no row for {missing} at d_model {dm}, n {n}")
                d, h, e = (at[(hd, s, dm, n)] for hd, s in chain)
                p, c = pair(d, h), pair(h, e)
                gain = p["total"] * c["total"] if p and c else None
                out.append(dict(dpe_size=size, base=base, d_model=dm, n=n, proj=p, core=c, gain=gain))
    return out


CORE_N = SEQ[-1]                                   # the attention core alone at the longest n (D33)
CORE_TOL = 0.005                                   # its cycles must be the same at each d_model, to 0.5 %


def fit_zero(xs: list, ys: list) -> float:
    """The value at x = 0 of the least-squares line through the points (xs, ys): two or more distinct x values."""
    if len(xs) != len(ys) or len(set(xs)) < 2:
        raise ValueError(f"no line through {list(zip(xs, ys))}")
    if not all(math.isfinite(v) for v in list(xs) + list(ys)):
        raise ValueError(f"a value that is not finite in {list(zip(xs, ys))}")
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx


def core(rows: list, ts: dict) -> dict:
    """The attention core alone at n = CORE_N (exp.md section 4, D33), for each (head, crossbar): area (tiles, an
    estimate: the head area at d_model = 0 from the line over its builds), fmax (MHz, the build at the first d_model),
    cycles (the core part of the time split), gops and density (GOPS per 1,000 tiles). ts: (head, crossbar, d_model,
    n) -> the time split (scripts/time_split.py). A head with fewer than two d_model builds with tiles, or with no
    Fmax or no time split at the first d_model, is not in the dict. Core cycles that change with d_model, or an area
    at or below 0, stop the function."""
    pt = {(r["head"], r["dpe_size"], r["d_model"]): r for r in rows if r["n"] == CORE_N}
    ops = flops(CORE_N, DMODEL[0], D)["dimm"]
    out = {}
    for head, size in SERIES:
        have = [dm for dm in DMODEL if (head, size, dm) in pt and pt[(head, size, dm)]["tiles"] is not None]
        cyc = [ts[(head, size, dm, CORE_N)]["core"] for dm in DMODEL if (head, size, dm, CORE_N) in ts]
        if cyc and max(cyc) > min(cyc) * (1 + CORE_TOL):
            raise ValueError(f"the core cycles of {head} {size} change with d_model ({min(cyc)} to {max(cyc)})")
        first = pt.get((head, size, DMODEL[0]))
        split = ts.get((head, size, DMODEL[0], CORE_N))
        if len(have) < 2 or first is None or first["fmax_mhz"] is None or split is None:
            continue
        area = fit_zero(have, [pt[(head, size, dm)]["tiles"] for dm in have])
        if not area > 0:
            raise ValueError(f"the core area of {head} {size} is {area:.0f} tiles")
        fmax, c = first["fmax_mhz"], split["core"]
        gops = ops * fmax / c / 1e3                # operations x MHz / cycles = 10^6 operations/s; / 10^3 = GOPS
        out[(head, size)] = dict(area=area, fmax=fmax, cycles=c, gops=gops, density=gops / area * 1e3)
    return out


def load() -> list:
    return points(builds(), dpe_cycles())


def write(rows: list, path: Path, cols: list = COLS) -> None:
    fmt = dict(fmax_mhz=lambda v: f"{v:.3f}", us=lambda v: f"{v:.2f}", adp_tiles_us=lambda v: f"{v:.0f}",
               inf_s_tile=lambda v: f"{v:.6g}", mflop_s_tile=lambda v: f"{v:.6g}",
               dimm_share=lambda v: f"{v:.2f}", **{k: (lambda v: f"{v:.4f}") for k in
                                                   ("gain", "gain_lo", "gain_hi", "area_gain", "time_gain")})
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: "" if r[k] is None else fmt[k](r[k]) if k in fmt else r[k] for k in cols})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv")
    a = ap.parse_args(argv)
    rows = load()
    print("Gain over the DSP-only head = its ADP / the ADP of the head (above 1: the head is better; tiles and Fmax: "
          "the builds at n = 2048)")
    print(f"{'head':<10}{'crossbar':<9}{'d_model':>8}" + "".join(f"{'n=' + str(n):>9}" for n in SEQ))
    for head, size in SERIES[1:]:
        for dm in DMODEL:
            sel = sorted((r for r in rows if (r["head"], r["dpe_size"], r["d_model"]) == (head, size, dm)),
                         key=lambda r: r["n"])
            cells = "".join(f"{r['gain']:>9.3f}" if r["gain"] is not None else f"{r['status']:>9}" for r in sel)
            print(f"{head:<10}{size:<9}{dm:>8}{cells}")
    print("\nThe d_model where the DPE-based head becomes better (gain rises through 1): the mean Fmax "
          "[the seeds for the head .. against it]")
    print(f"{'crossbar':<9}" + "".join(f"{'n=' + str(n):>17}" for n in SEQ))
    word = lambda v: "-" if v is None else (f"{v:.0f}" if isinstance(v, float) else v)       # noqa: E731
    for size in SIZES:
        cells = []
        for n in SEQ:
            s = sorted((r for r in rows if (r["head"], r["dpe_size"], r["n"]) == (DPE, size, n)), key=lambda r: r["d_model"])
            v, f, g = (break_even([r["d_model"] for r in s], [r[k] for r in s]) for k in ("gain", "gain_hi", "gain_lo"))
            cells.append(f"{word(v)} [{word(f)}..{word(g)}]")
        print(f"{size:<9}" + "".join(f"{c:>17}" for c in cells))
    by = {}
    for r in rows:
        by[r["status"]] = by.get(r["status"], 0) + 1
    print(f"{len(rows)} rows: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
    if a.csv:
        write(rows, Path(a.csv))
        print(f"csv: {a.csv} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
