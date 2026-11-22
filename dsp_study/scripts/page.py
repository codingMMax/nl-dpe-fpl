#!/usr/bin/env python3
"""page.py — the header and the head section of the page "DPE vs DSP comparison" (results/dpe_vs_dsp.html).
The page is the published artifact B7NRWjkF4TYCG8gq9gKWvw. This script writes two generated blocks into the file:
  <!-- gen:experiments -->   the experiment set and the definitions, in the header
  <!-- gen:head -->          the charts and the tables of the head with the output projection
Data: results/attention_o_n2048.csv (the 78 builds at n = 2048, scripts/collect.py) and scripts/head_sweep.py (each
point at each n: the gain over the DSP-only head, its seed range and its two parts). The other sections of the page
do not change. The DSP-only head is the baseline; the DPE-based and the Hybrid heads each get the same charts.
Chart 1 (win map): one row for each crossbar, a map for each head; a cell for each d_model and n with the gain, in the
colour of the head that is better. Chart 2 (one row for each crossbar): (a) the gain of each head against d_model, a
band over n with the lines of n = 128 and 2048, and a ring where the DPE-based head becomes better; (b) the
break-even map: the region of d_model and n where the DPE-based head is better, with the seed range and the six
models. Chart 3: one row for each crossbar, a panel for each d_model;
the FLOPs share behind, the throughput per area of the three heads in front. A value that a point does not have takes
out only its own mark (or cell); the panel names it.

  page.py                    writes the two blocks into results/dpe_vs_dsp.html
  page.py --adopt FILE       first makes results/dpe_vs_dsp.html from a saved copy of the published page (version 13)
"""
from __future__ import annotations

import argparse
import html
import math
import re
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent     # dsp_study/
sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect  # noqa: E402
import head_sweep as hs  # noqa: E402
import status  # noqa: E402

PAGE = STUDY / "results" / "dpe_vs_dsp.html"
DATE = "2026-11-20"                                # the day the last of the 78 builds at n = 2048 ended
CLS = {hs.DSP: "dsp", hs.HYB: "hyb", hs.DPE: "dpe"}
TAG = {hs.DSP: "DSP", hs.HYB: "Hybrid", hs.DPE: "DPE"}
MODULE = {hs.DSP: "dsp_attention_o", hs.HYB: "hybrid_attention_o", hs.DPE: "dpe_attention_o"}
NA = "unavailable"
RUN = "running"
WORD = {"ok": "", "running": RUN, "unavailable": NA, "no cycles": "no cycles"}
X0, X1 = 50.0, 992.0                               # the plot area of an SVG chart of width 1000
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
NTICK = {1024: "1K", 2048: "2K"}                   # the labels of the n axis
KIND = {hs.DSP: "d", hs.HYB: "o", hs.DPE: "s"}     # the mark of a head: a diamond, a circle, a square
UNIT = "inference/s/tile"                          # the unit of the throughput per area


# ---- numbers and text -------------------------------------------------------------------------------------------
def times(size: str) -> str:
    return size.replace("x", "×")


def shape(n, dm) -> str:
    return f"({n}, {dm}, {hs.D})"


def ticks(vmax: float) -> list:
    """Axis ticks above 0: the smallest step of 1, 2 or 5 times a power of ten that needs 5 ticks or fewer."""
    if not vmax > 0 or math.isinf(vmax):
        raise ValueError(f"no axis for a maximum of {vmax}")
    k = math.floor(math.log10(vmax)) - 1
    while True:
        for m in (1, 2, 5):
            step = m * 10.0 ** k
            n = math.ceil(vmax / step - 1e-9)
            if n <= 5:
                return [round(step * i, 10) for i in range(1, n + 1)]
        k += 1


def tips(lines: list) -> str:
    """The two attributes of a mark: the label for a screen reader and the lines of the tooltip."""
    e = [html.escape(s, quote=True) for s in lines]
    return f'aria-label="{"; ".join(e)}" data-tip="{"&#10;".join(e)}"'


def na(p: dict) -> str:
    """The word for a value that a row does not have (its status)."""
    return WORD[p["status"]] or NA


def who(p: dict) -> str:
    return p["head"] if p["head"] == hs.DSP else f'{p["head"]} · {times(p["dpe_size"])}'


def facts(p: dict) -> list:
    """The tooltip lines of one row after its headline."""
    out = [f"{who(p)} · {shape(p['n'], p['d_model'])}"]
    if p["fmax_mhz"] is None:
        return out + [f'Fmax {na(p)}']
    tiles = f'{p["tiles"]:,} tiles · {p["fmax_mhz"]:.1f} MHz'
    if p["cycles"] is None:
        return out + [tiles, f"cycles: {na(p)}"]
    out += [f'{tiles} · {p["cycles"]:,} cycles', f'{p["us"]:.2f} µs · ADP {p["adp_tiles_us"]:,.0f} tile·µs']
    if p["status"] == "running":
        out.append("a seed of this point or of its reference runs: the values change")
    return out


# ---- SVG pieces -------------------------------------------------------------------------------------------------
def ylabel(x: float, top: float, base: float, text: str) -> str:
    """The label of a y axis: it reads from the bottom to the top, at the middle of the axis."""
    return f'<text class="ttl" transform="translate({x:.0f},{(top + base) / 2:.0f}) rotate(-90)" text-anchor="middle">{text}</text>'


def xlabel(xa: float, xb: float, y: float, text: str) -> str:
    return f'<text class="ttl" x="{(xa + xb) / 2:.0f}" y="{y:.0f}" text-anchor="middle">{text}</text>'


def decades(vals: list) -> tuple:
    """The log axis for a list of values above 0: the powers of ten (lo, hi) that hold each value, hi > lo."""
    if not vals or not all(0 < v < math.inf for v in vals):          # also refuses NaN
        raise ValueError(f"no log axis for {vals}")
    lo, hi = math.floor(math.log10(min(vals))), math.ceil(math.log10(max(vals)))
    while 10.0 ** lo > min(vals):                  # log10 can round a value just past a power of ten onto it
        lo -= 1
    while 10.0 ** hi < max(vals):
        hi += 1
    return lo, max(hi, lo + 1)


def decade_label(k: int) -> str:
    """The label of the tick 10^k: the number itself from 0.0001 to 100,000, a power of ten outside that."""
    return f"{10.0 ** k:g}" if -4 <= k <= 5 else "10" + str(k).translate(SUP)


def y_lin(v: float, vlo: float, vhi: float, top: float, base: float) -> float:
    if not vlo <= v <= vhi:
        raise ValueError(f"value {v} outside the axis {vlo} to {vhi}")
    return base - (base - top) * (v - vlo) / (vhi - vlo)


def y_log(v: float, lo: int, hi: int, top: float, base: float) -> float:
    """The y of a value on a log axis from 10^lo to 10^hi."""
    if not (v > 0 and lo < hi and 10.0 ** lo <= v <= 10.0 ** hi):
        raise ValueError(f"value {v} outside the axis 10^{lo} to 10^{hi}")
    return base - (base - top) * (math.log10(v) - lo) / (hi - lo)


def series_mark(x: float, y: float, cls: str, kind: str) -> str:
    if kind == "o":
        return f'<circle class="mk {cls}" cx="{x:.1f}" cy="{y:.1f}" r="3.6"/>'
    if kind == "s":
        return f'<rect class="mk {cls}" x="{x - 3.3:.1f}" y="{y - 3.3:.1f}" width="6.6" height="6.6"/>'
    if kind == "d":
        return f'<path class="mk {cls}" d="M{x:.1f},{y - 4.6:.1f}L{x + 4.6:.1f},{y:.1f}L{x:.1f},{y + 4.6:.1f}L{x - 4.6:.1f},{y:.1f}Z"/>'
    raise ValueError(f"no mark of kind {kind!r}")


def point(x: float, y: float, lines: list, inner: str) -> str:
    """A mark with its tooltip: the hit area is a circle of radius 9 around the mark."""
    return (f'<g class="pt" tabindex="0" role="img" {tips(lines)}><circle cx="{x:.1f}" cy="{y:.1f}" r="9" '
            f'fill="transparent"/>{inner}</g>')


def path_of(xy: list) -> str:
    """A line through the points that exist; a None breaks it (a line joins two points next to each other only)."""
    d, pen = "", "M"
    for v in xy:
        if v is None:
            pen = "M"
            continue
        d, pen = d + f"{pen}{v[0]:.1f},{v[1]:.1f}", "L"
    return d


def gone_words(xa: float, y0: float, gone: list, step: float = -13.0) -> list:
    """The words of the series that have no mark, one line each from y0 (step -13: upward, 13: downward). When each
    series of a panel has the same word, one line says it."""
    words = {g.split(": ", 1)[1] for g in gone if ": " in g}
    if len(gone) == len(hs.SEQ) and len(words) == 1 and all(g.startswith("n = ") for g in gone):
        gone = [f"each n: {words.pop()}"]
    return [f'<text class="na" x="{xa + 6:.1f}" y="{y0 + step * i:.1f}">{g}</text>' for i, g in enumerate(gone)]


# ---- chart 1: the win map, one row for each crossbar -------------------------------------------------------------
M_TOP, M_CW, M_CH, M_PITCH = 52.0, 58.0, 22.0, 190.0   # the top of the first map, a cell, the row pitch
M_X = {hs.DPE: 96.0, hs.HYB: 570.0}                 # the left edge of the map of each head
FULL = 4.0                                         # log2 of the gain at full colour: 16x, and 1/16 for DSP-only
HEADS = (hs.DPE, hs.HYB)                           # the two heads with a crossbar, each against the DSP-only head


def gain_text(g: float) -> str:
    return f"{g:.2f}" if g < 9.995 else f"{g:.1f}"


def shade(g: float, head: str) -> tuple:
    """(class, percent) of a cell: the colour of the head that wins (the head at a gain above 1, DSP-only below 1),
    mixed with the page colour; the percent grows with |log2 gain| from 8 % to 70 % at 16x (the text stays clear)."""
    if not 0 < g < math.inf:                       # also refuses NaN
        raise ValueError(f"no colour for a gain of {g}")
    t = min(1.0, abs(math.log2(g)) / FULL)
    return (CLS[head] if g >= 1 else CLS[hs.DSP]), round(8 + 62 * t)


def gain_lines(p: dict, what: str = "gain") -> list:
    """The tooltip of a gain: the value and who is better, the seed range, the two parts, then the facts."""
    g = p["gain"]
    best = f"{p['head']} better" if g > 1 else ("equal" if g == 1 else "DSP-only better")
    return ([f"{what} {p[what]:.2f}× over DSP-only" + (f" · {best}" if what == "gain" else ""),
             f"seeds: {p['gain_lo']:.2f}× to {p['gain_hi']:.2f}×",
             f"gain {g:.2f}× = area {p['area_gain']:.2f}× · time {p['time_gain']:.2f}×"] + facts(p))


def win_map(rows: list, head: str, size: str, top: float) -> list:
    xa = M_X[head]
    base = top + M_CH * len(hs.SEQ)
    out = [f'<text class="ttl" x="{xa:.0f}" y="{top - 12:.0f}">{head} · {times(size)}</text>',
           f'<text class="ttl" x="{xa - 42:.0f}" y="{(top + base) / 2 + 4:.0f}" text-anchor="end">n</text>']
    at = {(p["n"], p["d_model"]): p for p in rows if (p["head"], p["dpe_size"]) == (head, size)}
    for j, n in enumerate(reversed(hs.SEQ)):       # n = 2048 on the top row
        y = top + j * M_CH
        out.append(f'<text class="tk" x="{xa - 6:.1f}" y="{y + M_CH / 2 + 3.5:.1f}" text-anchor="end">{n}</text>')
        for i, dm in enumerate(hs.DMODEL):
            x, p = xa + i * M_CW, at[(n, dm)]
            if p["gain"] is None:
                out.append(f'<rect class="nil" x="{x + 1:.1f}" y="{y + 1:.1f}" width="{M_CW - 2:.1f}" height="{M_CH - 2:.1f}"/>'
                           f'<text class="na" x="{x + M_CW / 2:.1f}" y="{y + M_CH / 2 + 3.5:.1f}" text-anchor="middle">{na(p)}</text>')
                continue
            cls, pct = shade(p["gain"], head)
            inner = (f'<rect class="cl" x="{x:.1f}" y="{y:.1f}" width="{M_CW:.1f}" height="{M_CH:.1f}" '
                     f'style="fill: color-mix(in srgb, var(--c-{cls}) {pct}%, var(--bg))"/>'
                     f'<text class="cv" x="{x + M_CW / 2:.1f}" y="{y + M_CH / 2 + 4:.1f}" text-anchor="middle">'
                     f'{gain_text(p["gain"])}</text>')
            out.append(f'<g class="pt cell" tabindex="0" role="img" {tips(gain_lines(p))}>{inner}</g>')
    for i, dm in enumerate(hs.DMODEL):
        out.append(f'<text class="shp" x="{xa + (i + 0.5) * M_CW:.1f}" y="{base + 15:.0f}" text-anchor="middle">{dm}</text>')
    out.append(xlabel(xa, xa + M_CW * len(hs.DMODEL), base + 31, "d_model"))
    return out


def chart_map(rows: list) -> str:
    out = []
    for r, size in enumerate(hs.SIZES):
        top = M_TOP + r * M_PITCH
        for head in HEADS:
            out += win_map(rows, head, size, top)
    label = ("For each crossbar: the gain of the DPE-based and of the Hybrid head over the DSP-only head (its throughput "
             "per area over that of DSP-only) at each d_model and n; the colour of the head that is better")
    height = M_TOP + (len(hs.SIZES) - 1) * M_PITCH + M_CH * len(hs.SEQ) + 42
    return f'<svg class="chart c" viewBox="0 0 1000 {height:.0f}" role="group" aria-label="{label}">{"".join(out)}</svg>'


# ---- chart 2: when the DPE-based head is better, and how much d_model sets the gain --------------------------------
MODELS = {128: "BERT-Tiny", 192: "DeiT-T", 256: "BERT-Mini", 384: "DeiT-S", 576: "SmolLM", 768: "BERT-base"}   # exp.md section 3
D_TOP, D_H, D_PITCH = 44.0, 170.0, 272.0           # the plot area of the first row, its height, the row pitch
A_X, A_W = 78.0, 390.0                             # panel (a): the gain against d_model
B_X, B_W = 600.0, 280.0                            # panel (b): the break-even map, n against d_model
EDGE_N = (hs.SEQ[0], hs.SEQ[-1])                   # the two n of the drawn lines; the band holds each n


def lg_frac(v: float, lo: float, hi: float) -> float:
    """The place of v on a log axis from lo to hi, 0 to 1."""
    if not lo <= v <= hi:
        raise ValueError(f"value {v} outside the axis {lo} to {hi}")
    return math.log2(v / lo) / math.log2(hi / lo)


def xa_dm(dm: float) -> float:
    return A_X + 12 + lg_frac(dm, hs.DMODEL[0], hs.DMODEL[-1]) * (A_W - 24)


def xb_n(n: float) -> float:
    return B_X + 12 + lg_frac(n, hs.SEQ[0], hs.SEQ[-1]) * (B_W - 24)


def yb_dm(dm: float, top: float, base: float) -> float:
    return base - lg_frac(dm, hs.DMODEL[0], hs.DMODEL[-1]) * (base - top)


def edge_dm(v) -> float | None:
    """The d_model of a break-even value on the map: the number, the lowest d_model for "below", the highest for
    "never", None when it is missing."""
    return None if v is None else {"below": hs.DMODEL[0], "never": hs.DMODEL[-1]}.get(v, v)


def be_words(v) -> str:
    return {None: "incomplete", "below": f"better already at d_model {hs.DMODEL[0]}",
            "never": f"not better up to d_model {hs.DMODEL[-1]}"}.get(
        v, f"better from d_model ≈ {v:.0f}" if isinstance(v, float) else str(v))


def series(rows: list, head: str, size: str, n: int) -> list:
    """The rows of one head, crossbar and n, in the order of DMODEL."""
    at = {p["d_model"]: p for p in rows if (p["head"], p["dpe_size"], p["n"]) == (head, size, n)}
    return [at[dm] for dm in hs.DMODEL]


def gain_panel(rows: list, size: str, top: float, base: float, lo: int, hi: int) -> list:
    """(a) The gain of each head against d_model: a band over the values of n, the lines of n = 128 (dashed) and
    n = 2048 (solid), the 1x line, and a ring where a DPE-based line rises through 1x."""
    xb = A_X + A_W
    out = [f'<text class="ttl" x="{A_X:.0f}" y="{top - 12:.0f}">Gain over DSP-only · {times(size)}</text>']
    for k in range(lo, hi + 1):
        y = y_log(10.0 ** k, lo, hi, top, base)
        out.append(f'<line class="{"one" if k == 0 else "grid"}" x1="{A_X:.1f}" x2="{xb:.1f}" y1="{y:.1f}" y2="{y:.1f}"/>'
                   f'<text class="tk" x="{A_X - 6:.1f}" y="{y + 3.5:.1f}" text-anchor="end">{decade_label(k)}×</text>')
    out.append(f'<line class="base" x1="{A_X:.1f}" x2="{xb:.1f}" y1="{base:.1f}" y2="{base:.1f}"/>')
    for dm in hs.DMODEL:
        out.append(f'<text class="shp" x="{xa_dm(dm):.1f}" y="{base + 15:.0f}" text-anchor="middle">{dm}</text>'
                   f'<text class="mname" x="{xa_dm(dm):.1f}" y="{base + 28:.0f}" text-anchor="middle">{MODELS[dm]}</text>')
    out.append(xlabel(A_X, xb, base + 44, "d_model (log)"))
    bands, lines, marks, rings, gone = [], [], [], [], []
    for head in HEADS:
        by_n = {n: series(rows, head, size, n) for n in hs.SEQ}
        cols = [[by_n[n][i]["gain"] for n in hs.SEQ] for i in range(len(hs.DMODEL))]
        if all(all(v is not None for v in c) for c in cols):         # the band needs each n at each d_model
            up = [(xa_dm(dm), y_log(max(c), lo, hi, top, base)) for dm, c in zip(hs.DMODEL, cols)]
            dn = [(xa_dm(dm), y_log(min(c), lo, hi, top, base)) for dm, c in zip(hs.DMODEL, cols)]
            pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in up + dn[::-1])
            bands.append(f'<polygon class="band {CLS[head]}" points="{pts}"/>')
        for n in EDGE_N:
            xy = []
            for dm, p in zip(hs.DMODEL, by_n[n]):
                if p["gain"] is None:
                    xy.append(None)
                    continue
                x, y = xa_dm(dm), y_log(p["gain"], lo, hi, top, base)
                xy.append((x, y))
                marks.append(point(x, y, [f"gain {p['gain']:.2f}× · d_model {dm} ({MODELS[dm]}) · n = {n}"]
                                   + gain_lines(p)[1:], series_mark(x, y, CLS[head], KIND[head])))
            dash = " dash" if n == EDGE_N[0] else ""
            if any(xy):
                lines.append(f'<path class="tl {CLS[head]}{dash}" d="{path_of(xy)}"/>')
            else:
                gone.append(f"{TAG[head]} n = {n}: {na(by_n[n][0])}")
            be = hs.break_even(list(hs.DMODEL), [p["gain"] for p in by_n[n]])
            if head == hs.DPE and isinstance(be, float):
                x, y = xa_dm(be), y_log(1.0, lo, hi, top, base)
                rings.append(point(x, y, [f"DPE-based better from d_model ≈ {be:.0f} at n = {n}", times(size)],
                                   f'<circle class="ring" cx="{x:.1f}" cy="{y:.1f}" r="5.5"/>')
                             + f'<text class="rl" x="{x:.1f}" y="{y + (17 if n == EDGE_N[0] else -9):.1f}" '
                               f'text-anchor="middle">n = {NTICK.get(n, n)}: {be:.0f}</text>')
    return out + bands + lines + marks + rings + gone_words(A_X, base - 6, gone)


def map_panel(rows: list, size: str, top: float, base: float) -> list:
    """(b) The break-even map: the d_model where the DPE-based head becomes better, against n; the region above it
    (DPE-based better), the region below it (DSP-only better), the seed range of the line, and the six models."""
    xr = B_X + B_W
    out = [f'<text class="ttl" x="{B_X:.0f}" y="{top - 12:.0f}">Where DPE-based is better · {times(size)}</text>']
    be, fav, aga = [], [], []
    for n in hs.SEQ:
        s = series(rows, hs.DPE, size, n)
        for out_list, key in ((be, "gain"), (fav, "gain_hi"), (aga, "gain_lo")):
            out_list.append(hs.break_even(list(hs.DMODEL), [p[key] for p in s]))
    xs = [xb_n(n) for n in hs.SEQ]
    ok = all(v is not None for v in be)
    if ok:
        line = [(x, yb_dm(edge_dm(v), top, base)) for x, v in zip(xs, be)]
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in line)
        out.append(f'<polygon class="reg dpe" points="{xs[0]:.1f},{top:.1f} {pts} {xs[-1]:.1f},{top:.1f}"/>'
                   f'<polygon class="reg dsp" points="{xs[0]:.1f},{base:.1f} {pts} {xs[-1]:.1f},{base:.1f}"/>')
        if all(v is not None for v in fav + aga):
            a = [(x, yb_dm(edge_dm(v), top, base)) for x, v in zip(xs, fav)]
            b = [(x, yb_dm(edge_dm(v), top, base)) for x, v in zip(xs, aga)]
            out.append(f'<polygon class="sband" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in a + b[::-1])}"/>')
    for dm in hs.DMODEL:                           # the six models of the sweep, as reference lines
        y = yb_dm(dm, top, base)
        out.append(f'<line class="mref" x1="{xs[0]:.1f}" x2="{xs[-1]:.1f}" y1="{y:.1f}" y2="{y:.1f}"/>'
                   f'<text class="tk" x="{B_X - 6:.1f}" y="{y + 3.5:.1f}" text-anchor="end">{dm}</text>'
                   f'<text class="mname" x="{xr + 4:.1f}" y="{y + 3.5:.1f}">{MODELS[dm]}</text>')
    out.append(f'<line class="base" x1="{B_X:.1f}" x2="{xr:.1f}" y1="{base:.1f}" y2="{base:.1f}"/>')
    for x, n in zip(xs, hs.SEQ):
        out.append(f'<text class="shp" x="{x:.1f}" y="{base + 15:.0f}" text-anchor="middle">{NTICK.get(n, n)}</text>')
    out.append(xlabel(B_X, xr, base + 31, "Sequence length n (log)"))
    out.append(ylabel(B_X - 40, top, base, "d_model (log)"))
    if ok:
        out.append(f'<text class="rl" x="{xs[0] + 4:.1f}" y="{top + 14:.1f}">DPE-based better</text>'
                   f'<text class="rl" x="{xs[-1] - 4:.1f}" y="{base - 7:.1f}" text-anchor="end">DSP-only better</text>')
    xy, marks, gone = [], [], []
    for x, n, v, f, g in zip(xs, hs.SEQ, be, fav, aga):
        if v is None:
            xy.append(None)
            gone.append(f"n = {n}: incomplete")
            continue
        y = yb_dm(edge_dm(v), top, base)
        xy.append((x, y))
        fw = lambda w: f"{w:.0f}" if isinstance(w, float) else be_words(w)      # noqa: E731
        tip = [f"n = {n}: DPE-based {be_words(v)}", f"seeds: {fw(f)} to {fw(g)}", f"DPE-based · {times(size)}"]
        kind = "bl" if isinstance(v, float) else "bl edge"            # a hollow mark: no break-even inside the sweep
        marks.append(point(x, y, tip, f'<circle class="{kind}" cx="{x:.1f}" cy="{y:.1f}" r="3.8"/>'))
    if any(xy):
        out.append(f'<path class="bline" d="{path_of(xy)}"/>')
    return out + marks + gone_words(B_X, top + 12, gone, 13.0)


def chart_dmodel(rows: list) -> str:
    have = [p["gain"] for p in rows if p["head"] in HEADS and p["gain"] is not None]
    lo, hi = decades(have + [1.0]) if have else (-1, 1)
    lo, hi = min(lo, -1), max(hi, 1)               # the 1x line is inside the axis
    out = []
    for r, size in enumerate(hs.SIZES):
        top = D_TOP + r * D_PITCH
        base = top + D_H
        out.append(ylabel(16, top, base, "Gain over DSP-only (log)"))
        out += gain_panel(rows, size, top, base, lo, hi)
        out += map_panel(rows, size, top, base)
    label = ("For each crossbar: the gain of the DPE-based and of the Hybrid head over the DSP-only head against "
             "d_model, and the region of d_model and n where the DPE-based head is better")
    height = D_TOP + (len(hs.SIZES) - 1) * D_PITCH + D_H + 56
    return f'<svg class="chart c" viewBox="0 0 1000 {height:.0f}" role="group" aria-label="{label}">{"".join(out)}</svg>'


# ---- chart 3: the FLOPs share and the throughput per area at each n ----------------------------------------------
T_TOP, T_BASE, T_PITCH = 44.0, 214.0, 262.0        # the plot area of a panel in the first row; the row pitch
T_W, T_GAP = 136.0, 18.0                           # the width of a panel and the gap between two panels


def y_pct(pct: float, top: float, base: float) -> float:
    if not 0 <= pct <= 100:
        raise ValueError(f"share {pct} outside 0 to 100")
    return base - (base - top) * pct / 100.0


def chart_trend(rows: list) -> str:
    """One row of panels for each crossbar, one panel for each d_model. Behind: the share of the DIMMs in the FLOPs
    of the head, under the share of the weight-static projections (left axis, percent). In front: the throughput per
    area of the DSP-only head and of the two heads with the crossbar of the row (right axis, log; a higher point is
    better). A point with no value has no mark, and a head with no value has no line: the panel names it."""
    have = [p["inf_s_tile"] for p in rows if p["inf_s_tile"] is not None]
    lo, hi = decades(have) if have else (0, 1)
    out = []
    for r, size in enumerate(hs.SIZES):
        top, base = T_TOP + r * T_PITCH, T_BASE + r * T_PITCH
        out.append(f'<text class="ttl" x="{X0:.0f}" y="{top - 26:.0f}">{times(size)}</text>')
        out.append(ylabel(12, top, base, "Share of FLOPs (%)"))
        for c, dm in enumerate(hs.DMODEL):
            xa = X0 + c * (T_W + T_GAP)
            xb = xa + T_W
            xs = [xa + 8 + i * (T_W - 16) / (len(hs.SEQ) - 1) for i in range(len(hs.SEQ))]
            sh = [hs.dimm_share(n, dm) for n in hs.SEQ]
            edge = " ".join(f"{x:.1f},{y_pct(s, top, base):.1f}" for x, s in zip(xs, sh))
            out.append(f'<text class="ttl" x="{xa:.0f}" y="{top - 8:.0f}">d_model {dm}</text>'
                       f'<rect class="ar proj" x="{xa:.1f}" y="{top:.1f}" width="{T_W:.1f}" height="{base - top:.1f}"/>'
                       f'<polygon class="ar dimm" points="{xa:.1f},{base:.1f} {xs[0]:.1f},{y_pct(sh[0], top, base):.1f} '
                       f'{edge} {xb:.1f},{y_pct(sh[-1], top, base):.1f} {xb:.1f},{base:.1f}"/>')
            for v in (20, 40, 60, 80, 100):
                y = y_pct(v, top, base)
                out.append(f'<line class="gridb" x1="{xa:.1f}" x2="{xb:.1f}" y1="{y:.1f}" y2="{y:.1f}"/>')
            if c == 0:
                out += [f'<text class="tk" x="{xa - 6:.1f}" y="{y_pct(v, top, base) + 3.5:.1f}" text-anchor="end">{v}</text>'
                        for v in (0, 20, 40, 60, 80, 100)]
            out.append(f'<polyline class="edge" points="{edge}"/>'
                       f'<line class="base" x1="{xa:.1f}" x2="{xb:.1f}" y1="{base:.1f}" y2="{base:.1f}"/>'
                       f'<line class="base" x1="{xb:.1f}" x2="{xb:.1f}" y1="{top:.1f}" y2="{base:.1f}"/>')
            for k in range(lo, hi + 1) if have else ():
                y = y_log(10.0 ** k, lo, hi, top, base)
                out.append(f'<line class="base" x1="{xb:.1f}" x2="{xb + 3:.1f}" y1="{y:.1f}" y2="{y:.1f}"/>')
                if c == len(hs.DMODEL) - 1:
                    out.append(f'<text class="tk" x="{xb + 6:.1f}" y="{y + 3.5:.1f}">{decade_label(k)}</text>')
            for x, n, s in zip(xs, hs.SEQ, sh):
                out.append(f'<text class="shp" x="{x:.1f}" y="{base + 15:.0f}" text-anchor="middle">{NTICK.get(n, n)}</text>')
                out.append(point(x, y_pct(s, top, base), [f"DIMM {s:.1f}% of the FLOPs",
                                                          f"Weight-static projections {100 - s:.1f}%", shape(n, dm)],
                                 f'<circle class="dot" cx="{x:.1f}" cy="{y_pct(s, top, base):.1f}" r="2.5"/>'))
            out.append(xlabel(xa, xb, base + 31, "n"))
            paths, marks, gone = [], [], []
            for head in (hs.DSP, hs.HYB, hs.DPE):   # the DSP-only head has no crossbar: it is in each row
                key = (head, hs.NO_XBAR if head == hs.DSP else size, dm)
                at = {p["n"]: p for p in rows if (p["head"], p["dpe_size"], p["d_model"]) == key}
                xy = []
                for x, n in zip(xs, hs.SEQ):
                    p = at[n]
                    if p["inf_s_tile"] is None:
                        xy.append(None)
                        continue
                    y = y_log(p["inf_s_tile"], lo, hi, top, base)
                    xy.append((x, y))
                    gain = [f'gain {p["gain"]:.2f}× over DSP-only'] if head != hs.DSP and p["gain"] else []
                    marks.append(point(x, y, [f'{p["inf_s_tile"]:.3g} {UNIT}'] + gain + facts(p),
                                       series_mark(x, y, CLS[head], KIND[head])))
                if any(xy):
                    paths.append(f'<path class="tl {CLS[head]}" d="{path_of(xy)}"/>')
                else:
                    gone.append(f"{TAG[head]}: {na(at[hs.SEQ[0]])}")
            out += paths + marks + gone_words(xa, base - 6, gone)
        right = X0 + len(hs.DMODEL) * (T_W + T_GAP) - T_GAP
        out.append(ylabel(right + 42, top, base, "Throughput per area (log)"))
    label = ("The share of the DIMMs and of the weight-static projections in the FLOPs of the attention head, and the "
             "throughput per area of each implementation, at each sequence length n, for each d_model and crossbar")
    height = T_BASE + (len(hs.SIZES) - 1) * T_PITCH + 40
    return f'<svg class="chart c" viewBox="0 0 1000 {height:.0f}" role="group" aria-label="{label}">{"".join(out)}</svg>'


# ---- tables -----------------------------------------------------------------------------------------------------
def cell(v, f="{:,}", cls="", word=NA) -> str:
    if v is None or v == "":
        return f'<td class="z">{word}</td>'
    if v == 0 and f == "{:,}":
        return '<td class="z">0</td>'
    return f'<td{cls}>{f.format(v)}</td>'


def impl(head: str, module=True) -> str:
    code = f"<code>{MODULE[head]}</code>" if module else ""
    return f'<td class="l"><span class="v {CLS[head]}">{TAG[head]}</span>{code}</td>'


def xbar_cell(head: str, size: str) -> str:
    return '<td class="l z">none</td>' if head == hs.DSP else f'<td class="l">{times(size)}</td>'


def table_share() -> str:
    out = ['<div class="scroll"><table>', "<thead><tr>",
           '<th class="l">d_model</th>' + "".join(f"<th>n = {n}</th>" for n in hs.SEQ), "</tr></thead>", "<tbody>"]
    out += [f'<tr><td class="shape l">{dm}</td>' + "".join(f"<td>{hs.dimm_share(n, dm):.1f}%</td>" for n in hs.SEQ) + "</tr>"
            for dm in hs.DMODEL]
    return "\n".join(out + ["</tbody>", "</table></div>"])


def table_builds(b: list) -> str:
    """The 78 builds at n = 2048, one row each, grouped by d_model."""
    by = {(r["head"], r["dpe_size"], int(r["d_model"])): r for r in b}
    out = ['<div class="scroll"><table>', "<thead><tr>",
           '<th class="l">d_model</th><th class="l">Implementation</th><th class="l">Crossbar</th>'
           "<th>Crossbars</th><th>DSPs</th><th>CLBs</th><th>Memory</th><th>Tiles</th><th>Device</th>"
           "<th>Fmax (MHz)</th><th>Seeds (MHz)</th><th>VPR peak (GiB)</th><th class=\"l\">Note</th>", "</tr></thead>"]
    for dm in hs.DMODEL:
        out.append("<tbody>")
        for i, (head, size) in enumerate(hs.SERIES):
            r = by[(head, size, dm)]
            first = f'<td class="shape l" rowspan="{len(hs.SERIES)}">{dm}</td>' if i == 0 else ""
            w = RUN if int(r["done"]) < len(status.SEEDS) and not r.get("tiles") else NA
            num = lambda k, t=int: t(r[k]) if r.get(k) not in (None, "") else None     # noqa: E731
            seeds = " · ".join(f"{s}: {float(f):.1f}" for s, f in zip(r["seeds"].split(), r["fmax_seed_mhz"].split()))
            note = html.escape(r.get("note") or "")
            out.append("<tr>" + first + impl(head) + xbar_cell(head, size) + cell(num("xbar"), word=w)
                       + cell(num("dsp"), word=w) + cell(num("clb"), word=w) + cell(num("mem"), word=w)
                       + cell(num("tiles"), word=w) + cell(r.get("device") or None, "{}", word=w)
                       + cell(num("fmax_mhz", float), "{:.1f}", word=w) + cell(seeds or None, "{}", word=w)
                       + cell(num("vpr_gib", float), "{:.1f}", word="")
                       + f'<td class="l note">{note}</td></tr>')
        out.append("</tbody>")
    return "\n".join(out + ["</table></div>"])


def table_sweep(rows: list, key: str, f: str, series: tuple) -> str:
    out = ['<div class="scroll"><table>', "<thead><tr>",
           '<th class="l">d_model</th><th class="l">Implementation</th><th class="l">Crossbar</th>'
           + "".join(f"<th>n = {n}</th>" for n in hs.SEQ), "</tr></thead>"]
    for dm in hs.DMODEL:
        out.append("<tbody>")
        for i, s in enumerate(series):
            v = sorted((p for p in rows if (p["head"], p["dpe_size"], p["d_model"]) == s + (dm,)), key=lambda p: p["n"])
            first = f'<td class="shape l" rowspan="{len(series)}">{dm}</td>' if i == 0 else ""
            out.append("<tr>" + first + impl(s[0], module=False) + xbar_cell(*s)
                       + "".join(cell(p[key], f, word=na(p)) for p in v) + "</tr>")
        out.append("</tbody>")
    return "\n".join(out + ["</table></div>"])


def table_parts(rows: list) -> str:
    """The two parts of the gain of each head: the area part (the same at each n) and the time part at each n."""
    out = ['<div class="scroll"><table>', "<thead><tr>",
           '<th class="l">d_model</th><th class="l">Implementation</th><th class="l">Crossbar</th><th>Area part</th>'
           + "".join(f"<th>Time part, n = {n}</th>" for n in hs.SEQ), "</tr></thead>"]
    series = hs.SERIES[1:]
    for dm in hs.DMODEL:
        out.append("<tbody>")
        for i, s in enumerate(series):
            v = sorted((p for p in rows if (p["head"], p["dpe_size"], p["d_model"]) == s + (dm,)), key=lambda p: p["n"])
            first = f'<td class="shape l" rowspan="{len(series)}">{dm}</td>' if i == 0 else ""
            out.append("<tr>" + first + impl(s[0], module=False) + xbar_cell(*s)
                       + cell(v[0]["area_gain"], "{:.2f}×", word=na(v[0]))
                       + "".join(cell(p["time_gain"], "{:.2f}×", word=na(p)) for p in v) + "</tr>")
        out.append("</tbody>")
    return "\n".join(out + ["</table></div>"])


# ---- the two blocks ---------------------------------------------------------------------------------------------
def details(summary: str, body: str) -> str:
    return f'<details class="tbl"><summary>{summary}</summary>\n{body}\n</details>'


def figure(leg: str, svg: str) -> str:
    return f'<figure class="chart">\n{leg}\n<div class="scroll">{svg}</div>\n</figure>'


def key_svg(cls: str, mark: str, line=True) -> str:
    ln = '<line x1="1" y1="5" x2="27" y2="5"/>' if line else ""
    return f'<svg class="key {cls}" viewBox="0 0 28 10" width="28" height="10" aria-hidden="true">{ln}{mark}</svg>'


def legend_map() -> str:
    """The legend of chart 1: the colour of the head that is better, two steps of each, and how to read a cell."""
    def sw(c: str, g: float) -> str:
        _, pct = shade(g, hs.DPE)
        return f'<i class="sw" style="background: color-mix(in srgb, var(--c-{c}) {pct}%, var(--bg))"></i>'
    items = [f'{sw("dpe", 2)}{sw("dpe", 16)}DPE-based better', f'{sw("hyb", 2)}{sw("hyb", 16)}Hybrid better',
             f'{sw("dsp", 0.5)}{sw("dsp", 1 / 16)}DSP-only better',
             "Number: the gain over DSP-only (its throughput per area ÷ that of DSP-only); higher is better. "
             "The colour is full at 16× (and at 1/16)."]
    return '<div class="legend">' + "".join(f"<span>{i}</span>" for i in items) + "</div>"


def legend_dmodel() -> str:
    """The legend of chart 2: the band and the two lines of each head, the 1x line, the ring, the two regions."""
    items = []
    for head, mark in ((hs.DPE, '<rect x="10.7" y="1.7" width="6.6" height="6.6"/>'), (hs.HYB, '<circle cx="14" cy="5" r="3.6"/>')):
        items.append(f'<i class="sw band {CLS[head]}"></i>{key_svg(f"{CLS[head]} dash", mark)}'
                     f'{key_svg(CLS[head], mark)}{head}: band over n = {hs.SEQ[0]} to {hs.SEQ[-1]}; '
                     f'dashed n = {EDGE_N[0]}, solid n = {EDGE_N[1]}')
    items += ['<i class="ln"></i>1× = DSP-only',
              key_svg("ringk", '<circle cx="14" cy="5" r="4"/>', line=False) + "d_model where DPE-based becomes better",
              '<i class="sw reg dpe"></i>DPE-based better', '<i class="sw reg dsp"></i>DSP-only better',
              '<i class="sw sband"></i>seed range of the break-even line',
              "Hybrid: better than DSP-only at each point (no break-even)"]
    return '<div class="legend">' + "".join(f"<span>{i}</span>" for i in items) + "</div>"


def table_break_even(rows: list) -> str:
    """The d_model where the DPE-based head becomes better, at each crossbar and n, with the seed range."""
    out = ['<div class="scroll"><table>', "<thead><tr>", '<th class="l">Crossbar</th>'
           + "".join(f"<th>n = {n}</th>" for n in hs.SEQ), "</tr></thead>", "<tbody>"]
    w = lambda v: f"{v:.0f}" if isinstance(v, float) else be_words(v)              # noqa: E731
    for size in hs.SIZES:
        cells_ = []
        for n in hs.SEQ:
            s = series(rows, hs.DPE, size, n)
            v, f, g = (hs.break_even(list(hs.DMODEL), [p[k] for p in s]) for k in ("gain", "gain_hi", "gain_lo"))
            cells_.append(f'<td>{html.escape(w(v))}<span class="d">seeds {html.escape(w(f))} to {html.escape(w(g))}</span></td>')
        out.append(f'<tr><td class="l">{times(size)}</td>' + "".join(cells_) + "</tr>")
    return "\n".join(out + ["</tbody>", "</table></div>"])


def legend_trend() -> str:
    items = ['<i class="sw dimm"></i>DIMM (QK<sup>T</sup>, PV)', '<i class="sw proj"></i>Weight-static projections',
             key_svg("dsp", '<path d="M14,0.4L18.6,5L14,9.6L9.4,5Z"/>') + "DSP-only",
             key_svg("hyb", '<circle cx="14" cy="5" r="3.6"/>') + "Hybrid",
             key_svg("dpe", '<rect x="10.7" y="1.7" width="6.6" height="6.6"/>') + "DPE-based",
             f"Throughput per area in {UNIT}, right axis (log); higher is better"]
    return '<div class="legend">' + "".join(f"<span>{i}</span>" for i in items) + "</div>"


def head_block(b: list, rows: list) -> str:
    seq = f"n = {hs.SEQ[0]} to {hs.SEQ[-1]}"
    return "\n".join([
        f"<h3>Gain over the DSP-only head at each d_model and n</h3>",
        figure(legend_map(), chart_map(rows)),
        details("Gain over DSP-only", table_sweep(rows, "gain", "{:.2f}×", hs.SERIES[1:])),
        "<h3>When the DPE-based head is better: d_model sets the gain</h3>",
        figure(legend_dmodel(), chart_dmodel(rows)),
        details("d_model where the DPE-based head becomes better", table_break_even(rows)),
        details("Area part and time part of the gain", table_parts(rows)),
        f"<h3>FLOPs share and throughput per area at {seq}</h3>",
        figure(legend_trend(), chart_trend(rows)),
        details(f"Throughput per area ({UNIT})", table_sweep(rows, "inf_s_tile", "{:.3g}", hs.SERIES)),
        details("Cycles", table_sweep(rows, "cycles", "{:,}", hs.SERIES)),
        details("DIMM share of the FLOPs", table_share()),
        details(f"The {len(b)} builds at n = {status.BUILD_NS[0]}", table_builds(b)),
    ])


def experiments_block(b: list) -> str:
    done = sum(1 for r in b if int(r["done"]) == len(status.SEEDS))
    leg, sim, mod = "Legacy simulator (DPE-based)", "iverilog", "cycle model"
    rows = [("DIMM", "5 shapes M×N×K", "DSP-only, DPE-based", "128×64", "10", f"{leg}; {sim} (DSP-only)"),
            ("Projection", "128×64×128", "DSP-only, DPE-based", "128×64", "2", f"{leg}; {sim} (DSP-only)"),
            ("Softmax", "4 shapes (S, N, D)", "DSP-only, DPE-based", "128×64", "8", f"{leg}; {sim} (DSP-only)"),
            ("EXP / LOG", "2 functions", "CLB tables, NL-DPE", "128×64", "4", sim),
            ("Full attention head, no output projection", "6 shapes (n, d_model, d_head)", "DSP-only, DPE-based",
             "128×64", "12", f"{leg}; {sim} (DSP-only)"),
            ("Full attention head, with output projection",
             f"n = {', '.join(map(str, hs.SEQ))}; d_model = {', '.join(map(str, hs.DMODEL))}; d_head = {hs.D}",
             "DSP-only, Hybrid, DPE-based", ", ".join(times(s) for s in hs.SIZES),
             f"{len(b)} at n = {status.BUILD_NS[0]}, 3 seeds each; {done} done", f"{leg}; {mod} (Hybrid, DSP-only)")]
    tab = ['<div class="scroll"><table class="exp">', "<thead><tr><th>Block</th><th>Shapes</th><th>Implementations</th>"
           "<th>Crossbar</th><th>VTR builds</th><th>Cycles</th></tr></thead>", "<tbody>"]
    tab += ["<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows]
    tab += ["</tbody>", "</table></div>"]
    cells = ", ".join(f"{a} at {times(s)}" for s, a in collect.CELLS.items())
    acc = [f"{r['head']} {times(r['dpe_size'])} d_model {r['d_model']} (seed {r['accepted']})" for r in b if r["accepted"]]
    ins = [f"{status.NAMES[v]} {times(s)} d_model {dm} (seed {', '.join(map(str, ss))})"
           for (v, s, dm), ss in status.IN_MEAN.items()]
    defs = [f"Tiles = CLBs + A × crossbars + 4 × DSPs + 2 × memories. A = {cells}.",
            "µs = cycles ÷ Fmax. ADP = tiles × µs.",
            "Fmax of a point: the mean of its seeds 11, 13 and 17 (the column Seeds). A seed that does not route and "
            f"that the plan accepts is not in the mean: {'; '.join(acc) or 'none'}. An extra seed is not in the mean, "
            f"but the user put one in the mean in its place: {'; '.join(ins) or 'none'}.",
            "Gain of a head = the ADP of the DSP-only head ÷ the ADP of the head, at the same d_model and n. It is the "
            "throughput per area of the head ÷ that of the DSP-only head. Above 1: the head is better.",
            "Gain = area part × time part. Area part = DSP-only tiles ÷ head tiles (the same at each n). Time part = "
            "DSP-only µs ÷ head µs.",
            "Seed range of a gain: the gain from the seeds that favor the head most (its highest seed Fmax, the "
            "lowest of the DSP-only head) and least (the opposite).",
            f"Throughput per area = 1 ÷ (tiles × seconds for one inference) = 10⁶ ÷ ADP, in {UNIT}. One inference: one "
            "pass of the head over its n tokens. A higher value is better.",
            "DIMM M×N×K: C (M×N) = A (M×K) · B (K×N); K is the reduction dimension, as in NVIDIA's GEMM guide.",
            "Cycles: DPE from the cycle-exact legacy simulator, hybrid and DSP from iverilog. The head with output "
            "projection: hybrid and DSP from the cycle model.",
            "Hybrid exists for the full head only: the projections of the DPE-based head, the DIMMs and the softmax "
            "of the DSP-only head.",
            f"Head with output projection: tiles and Fmax from the build at n = {status.BUILD_NS[0]}, at each n; cycles "
            "at each n. The cycles at a shorter n assume a length register that the RTL does not have: they are estimates.",
            "Device: the busiest block type of each build is at most 90 % used.",
            "FLOPs of one head (1 MAC = 2 FLOPs): DIMMs (QK<sup>T</sup>, PV) 4 × n² × d_head; weight-static projections "
            "(Q, K, V, output) 8 × n × d_model × d_head. The softmax has no MAC.",
            "DSP-only head with output projection: one head for each d_model (S = 64, Q = 8). It is the reference at "
            "each crossbar.",
            f"{NA.capitalize()}: the VTR build gave no result. No cycles: the legacy simulator has no record of the point."]
    if any(int(r["done"]) < len(status.SEEDS) for r in b):
        defs.append(f"{RUN.capitalize()}: a seed of the point, or of its DSP-only reference, runs; the values change.")
    return "\n".join([
        f'<p class="meta">NL-DPE crossbars {", ".join(times(s) for s in hs.SIZES)} · int8 · VTR seeds 11, 13, 17 '
        f'(mean Fmax), channel width 300 · {DATE}</p>',
        "\n".join(tab),
        details("Definitions", '<ul class="defs">\n' + "\n".join(f"<li>{d}</li>" for d in defs) + "\n</ul>"),
    ])


def put(text: str, name: str, body: str) -> str:
    """Replace what is between <!-- gen:name --> and <!-- /gen:name -->. The two markers must occur one time each."""
    a, z = f"<!-- gen:{name} -->", f"<!-- /gen:{name} -->"
    if text.count(a) != 1 or text.count(z) != 1 or text.index(a) > text.index(z):
        raise ValueError(f"the page must have the markers {a} and {z} one time each, in this order")
    return text[:text.index(a) + len(a)] + "\n" + body + "\n" + text[text.index(z):]


# ---- the styles ---------------------------------------------------------------------------------------------------
CSS = """/* the head with output projection: the legend sample of the 1x line, the label of a bar with no value, the
   experiment table. The text of a bar has an edge in the page colour, which keeps it clear of a line behind it. */
.ln { display: inline-block; width: 14px; border-top: 1px solid var(--muted); margin-right: 6px; vertical-align: middle; }
svg.chart text.na { fill: var(--muted); font-size: 10.5px; }
svg.chart text.na, svg.chart text.val { paint-order: stroke; stroke: var(--bg); stroke-width: 3px; stroke-linejoin: round; }
table.exp { min-width: 760px; }
table.exp th, table.exp td { text-align: left; }
table.exp td { white-space: normal; vertical-align: top; }
table.exp td:first-child { white-space: nowrap; }
"""


CSS_TREND = """/* the charts of the head. Chart 1: a cell has the colour of the head that is better, mixed with the page colour
   (the percent is in its style), a gap of the page colour around it, and the text ink. Chart 2: (a) a tint band of
   each head over the values of n, its line at n = 128 (dashed) and at n = 2048 (solid), a ring at a break-even;
   (b) the two regions are light tints of the head that is better, the seed range a tint of the text ink, the
   break-even line the text ink. Chart 3: the two shares are tints of the text ink behind the plot; the edge of the
   DIMM share has no mark: a dot shows at the pointer or at the keyboard focus. */
svg.chart .band.dpe, .sw.band.dpe { fill: color-mix(in srgb, var(--c-dpe) 16%, transparent); background: color-mix(in srgb, var(--c-dpe) 16%, transparent); }
svg.chart .band.hyb, .sw.band.hyb { fill: color-mix(in srgb, var(--c-hyb) 16%, transparent); background: color-mix(in srgb, var(--c-hyb) 16%, transparent); }
svg.chart .tl.dash, .key.dash line { stroke-dasharray: 5 4; }
svg.chart .ring, .key.ringk circle { fill: none; stroke: var(--fg); stroke-width: 1.5; }
svg.chart text.rl { fill: var(--fg); font-size: 10.5px; font-weight: 600; paint-order: stroke; stroke: var(--bg); stroke-width: 3px; stroke-linejoin: round; }
svg.chart text.mname { fill: var(--muted); font-size: 9.5px; }
svg.chart .reg.dpe, .sw.reg.dpe { fill: color-mix(in srgb, var(--c-dpe) 18%, var(--bg)); background: color-mix(in srgb, var(--c-dpe) 18%, var(--bg)); }
svg.chart .reg.dsp, .sw.reg.dsp { fill: color-mix(in srgb, var(--c-dsp) 18%, var(--bg)); background: color-mix(in srgb, var(--c-dsp) 18%, var(--bg)); }
svg.chart .sband, .sw.sband { fill: color-mix(in srgb, var(--fg) 16%, transparent); background: color-mix(in srgb, var(--fg) 16%, transparent); }
svg.chart .bline { fill: none; stroke: var(--fg); stroke-width: 2; }
svg.chart .bl { fill: var(--fg); stroke: var(--bg); stroke-width: 1.5; }
svg.chart .bl.edge { fill: var(--bg); stroke: var(--fg); }
svg.chart .mref { stroke: var(--muted); stroke-width: 1; stroke-dasharray: 2 3; opacity: 0.7; }
svg.chart .cl { stroke: var(--bg); stroke-width: 2; }
svg.chart text.cv { fill: var(--fg); font-size: 11px; font-variant-numeric: tabular-nums; pointer-events: none; }
svg.chart .nil { fill: none; stroke: var(--group); stroke-dasharray: 3 3; }
svg.chart .pt.cell:hover .cl, svg.chart .pt.cell:focus-visible .cl { stroke: var(--fg); stroke-width: 1.5; }
svg.chart text.hd { fill: var(--fg); font-size: 14px; font-weight: 600; }
.legend .sw + .sw { margin-left: -4px; }
.sw.dimm, svg.chart .ar.dimm { background: color-mix(in srgb, var(--muted) 26%, var(--bg)); fill: color-mix(in srgb, var(--muted) 26%, var(--bg)); }
.sw.proj, svg.chart .ar.proj { background: color-mix(in srgb, var(--muted) 8%, var(--bg)); fill: color-mix(in srgb, var(--muted) 8%, var(--bg)); }
.sw.dimm, .sw.proj { box-shadow: inset 0 0 0 1px var(--group); }
svg.chart .gridb { stroke: var(--bg); stroke-width: 1; opacity: 0.75; }
svg.chart .edge { fill: none; stroke: var(--muted); stroke-width: 1.25; }
svg.chart text.in { fill: var(--muted); font-size: 11px; }
svg.chart .tl { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
svg.chart .tl.dsp, .key.dsp line { stroke: var(--c-dsp); }
svg.chart .tl.hyb, .key.hyb line { stroke: var(--c-hyb); }
svg.chart .tl.dpe, .key.dpe line { stroke: var(--c-dpe); }
svg.chart .pt { outline: none; }
svg.chart .pt .mk { stroke: var(--bg); stroke-width: 1.5; }
svg.chart .pt .dot { fill: var(--fg); opacity: 0; }
svg.chart .pt:hover .mk, svg.chart .pt:focus-visible .mk { stroke: var(--fg); }
svg.chart .pt:hover .dot, svg.chart .pt:focus-visible .dot { opacity: 1; }
.key { vertical-align: middle; margin-right: 6px; overflow: visible; }
.key + .key { margin-left: -4px; }
.key line { stroke-width: 2; }
.key.dsp path { fill: var(--c-dsp); }
.key.hyb circle { fill: var(--c-hyb); }
.key.dpe rect { fill: var(--c-dpe); }
td.note { white-space: normal; min-width: 220px; color: var(--muted); font-size: 12.5px; }
"""


def style(text: str) -> str:
    """The page with the styles of the charts between /* trend:css */ and /* /trend:css */. A page with no such block
    gets it before the marker /* /chart:css */. A second run changes nothing."""
    a, z, end = "/* trend:css */", "/* /trend:css */", "/* /chart:css */"
    if a not in text and z not in text:
        if text.count(end) != 1:
            raise ValueError(f"the page must have the marker {end} one time")
        text = text.replace(end, f"{a}\n{z}\n{end}")
    if text.count(a) != 1 or text.count(z) != 1 or text.index(a) > text.index(z):
        raise ValueError(f"the page must have the markers {a} and {z} one time each, in this order")
    return text[:text.index(a) + len(a)] + "\n" + CSS_TREND + text[text.index(z):]


def adopt(saved: str) -> str:
    """Version 13 of the page -> the page source with the two empty blocks. Each edit must apply exactly one time."""
    def sub(pattern: str, repl: str, text: str) -> str:
        new, k = re.subn(pattern, lambda m: repl, text, flags=re.S)
        if k != 1:
            raise ValueError(f"{k} matches for {pattern[:50]!r}; the saved page is not version 13")
        return new
    t = saved
    t = sub(r"\A<!doctype html><html><head>[^\n]*</head><body>\n", "", t)          # the frame of the publish step
    t = sub(r"\n</body></html>\s*\Z", "\n", t)
    t = sub(r'    <p class="meta">.*?</details>\n(?=  </header>)', "    <!-- gen:experiments -->\n    <!-- /gen:experiments -->\n", t)
    t = sub(r'(?<=<h2>Full attention head</h2>\n)    <figure class="chart">.*?</figure>\n',
            "    <!-- gen:head -->\n    <!-- /gen:head -->\n", t)
    t = sub(r'(?<=<!-- /gen:head -->\n)    <details class="tbl"><summary>Table</summary>',
            '    <details class="tbl"><summary>Six shapes, no output projection (2026-11-11)</summary>', t)
    t = sub(r"<summary>Blocks built alone at \(128, 128, 64\)</summary>",
            "<summary>Blocks built alone at (128, 128, 64), no output projection</summary>", t)
    t = sub(r"/\* /chart:css \*/", CSS + "/* /chart:css */", t)
    return t


def read_builds(path: Path = hs.BUILDS) -> list:
    import csv
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--adopt")
    ap.add_argument("--builds", default=str(hs.BUILDS), help="the builds file (default results/attention_o_n2048.csv)")
    ap.add_argument("--out", default=str(PAGE), help="the page to write (default results/dpe_vs_dsp.html)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.adopt:
        out.write_text(adopt(Path(a.adopt).read_text(encoding="utf-8")), encoding="utf-8")
        print(f"adopted: {out}")
    b = read_builds(Path(a.builds))
    rows = hs.points(hs.builds(Path(a.builds)), hs.dpe_cycles())
    src = out if out.exists() else PAGE
    t = style(src.read_text(encoding="utf-8"))
    t = put(t, "experiments", experiments_block(b))
    t = put(t, "head", head_block(b, rows))
    out.write_text(t, encoding="utf-8")
    marks = t.count('class="pt"')
    print(f"page: {out} ({len(t.encode()):,} bytes, {marks} chart marks; rows: "
          + ", ".join(f"{k} {sum(1 for r in rows if r['status'] == k)}" for k in WORD if any(r['status'] == k for r in rows))
          + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
