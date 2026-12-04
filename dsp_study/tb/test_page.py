#!/usr/bin/env python3
"""test_page.py — the head section of the page (scripts/page.py) for the sweep at n = 2048: each value that exists has
its cell or its mark, a value that a point does not have takes out only its own cell or mark and the chart names it,
the colour of a cell is the colour of the head that is better, the tables have a row for each point, and the generated
blocks replace only what is between their markers. Fake rows; no VTR.
Run: python3 tb/test_page.py  (one line per test, exit 1 on a failure)."""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "scripts"))
import head_sweep as hs  # noqa: E402
import page  # noqa: E402
import time_split  # noqa: E402


def fake(over=None):
    """The 390 rows of a full fake sweep: the DPE-based head gets better with d_model (it crosses 1 near 256), the
    Hybrid head is better everywhere."""
    b, dpe = {}, {}
    for dm in hs.DMODEL:
        for head, size in hs.SERIES:
            tiles = {hs.DSP: 1000, hs.HYB: 200}.get(head, int(4000 * 128 / dm))
            b[(head, size, dm)] = dict(tiles=tiles, fmax=100.0, fmax_lo=95.0, fmax_hi=105.0, done=3, note="")
            for n in hs.SEQ:
                if head == hs.DPE:
                    dpe[(size, n, dm)] = hs.cycles(hs.DSP, hs.NO_XBAR, n, dm, {})
    for k, v in (over or {}).items():
        b[k].update(v)
    return hs.points(b, dpe)


GONE = dict(fmax=None, fmax_lo=None, fmax_hi=None)


def marks(svg: str, cls: str) -> int:
    """The marks of one series class (for example 'dpe') in an SVG."""
    return len(re.findall(rf'class="mk {re.escape(cls)}"', svg))


def cells(svg: str, head: str) -> list:
    """The (gain text, colour class, percent) of each cell of the maps of one head, from its tooltip and its style."""
    out = []
    for g in re.findall(r'<g class="pt cell"[^>]*>.*?</g>', svg):
        if f"&#10;{head} · " not in g:
            continue
        cls, pct = re.search(r"var\(--c-(\w+)\) (\d+)%", g).groups()
        out.append((re.search(r'class="cv"[^>]*>([^<]+)<', g).group(1), cls, int(pct)))
    return out


def t_each_gain_has_its_cell_with_its_number():
    rows = fake()
    svg = page.chart_map(rows)
    for head in page.HEADS:
        have = [r for r in rows if r["head"] == head]
        got = cells(svg, head)
        assert len(got) == len(have) == len(hs.SIZES) * len(hs.DMODEL) * len(hs.SEQ), (head, len(got))
        assert sorted(t for t, _, _ in got) == sorted(page.gain_text(r["gain"]) for r in have), head
    assert svg.count('class="nil"') == 0


def t_the_cell_has_the_colour_of_the_head_that_is_better():
    rows = fake()
    svg = page.chart_map(rows)
    dpe = cells(svg, hs.DPE)
    assert {c for t, c, _ in dpe if float(t) > 1} == {"dpe"} and {c for t, c, _ in dpe if float(t) < 1} == {"dsp"}, dpe
    assert {c for _, c, _ in cells(svg, hs.HYB)} == {"hyb"}                    # the Hybrid head is better everywhere


def t_shade_follows_the_log_of_the_gain():
    assert page.shade(1.0, hs.DPE) == ("dpe", 8) and page.shade(16.0, hs.HYB) == ("hyb", 70)
    assert page.shade(1 / 16, hs.DPE) == ("dsp", 70) and page.shade(1000.0, hs.DPE) == ("dpe", 70)   # full colour
    assert page.shade(1e-6, hs.HYB) == ("dsp", 70)
    assert page.shade(2.0, hs.DPE)[1] == page.shade(0.5, hs.DPE)[1]               # the same factor, the same depth
    pcts = [page.shade(2.0 ** k, hs.DPE)[1] for k in range(0, 6)]
    assert pcts == sorted(pcts) and len(set(pcts[:5])) == 5, pcts
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        try:
            page.shade(bad, hs.DPE)
        except ValueError:
            continue
        raise AssertionError(bad)


def t_gain_text():
    assert [page.gain_text(g) for g in (0.256, 1.0, 9.99, 9.996, 33.14)] == ["0.26", "1.00", "9.99", "10.0", "33.1"]


def t_a_missing_gain_takes_out_only_its_cell():
    rows = fake({(hs.DPE, "256x64", 384): dict(GONE, done=1)})
    svg = page.chart_map(rows)
    gone = [r for r in rows if r["gain"] is None and r["head"] != hs.DSP]
    assert len(gone) == len(hs.SEQ) and all(r["status"] == "running" for r in gone), len(gone)
    assert len(cells(svg, hs.DPE)) == len(hs.SIZES) * len(hs.DMODEL) * len(hs.SEQ) - len(hs.SEQ)
    assert len(cells(svg, hs.HYB)) == len(hs.SIZES) * len(hs.DMODEL) * len(hs.SEQ)
    assert svg.count('class="nil"') == len(hs.SEQ) and svg.count(">running</text>") == len(hs.SEQ)


def dmodel_rows(over=None):
    """A fake sweep where the DPE-based gain rises through 1 between d_model 192 and 256 at each n and crossbar."""
    return fake(over)


def t_each_gain_of_the_two_lines_has_its_mark():
    rows = dmodel_rows()
    svg = page.chart_dmodel(rows)
    for head in page.HEADS:
        want = sum(1 for r in rows if r["head"] == head and r["n"] in page.EDGE_N and r["gain"] is not None)
        assert marks(svg, page.CLS[head]) == want == len(hs.SIZES) * len(hs.DMODEL) * 2, (head, marks(svg, page.CLS[head]))
        assert svg.count(f'class="band {page.CLS[head]}"') == len(hs.SIZES)
        assert svg.count(f'class="tl {page.CLS[head]} dash"') == len(hs.SIZES)        # n = 128
        assert svg.count(f'class="tl {page.CLS[head]}"') == len(hs.SIZES)             # n = 2048


def t_rings_and_the_map_follow_the_break_even():
    rows = dmodel_rows()
    svg = page.chart_dmodel(rows)
    be = [hs.break_even(list(hs.DMODEL), [p["gain"] for p in page.series(rows, hs.DPE, s, n)])
          for s in hs.SIZES for n in page.EDGE_N]
    assert all(isinstance(v, float) and 192 < v < 576 for v in be), be
    assert svg.count('class="ring"') == len(be)                                        # one ring for each line
    assert svg.count('class="bl"') == len(hs.SIZES) * len(hs.SEQ) and svg.count('class="bl edge"') == 0
    assert svg.count('class="reg dpe"') == svg.count('class="reg dsp"') == svg.count('class="sband"') == len(hs.SIZES)
    assert all(svg.count(f">{m}</text>") == 2 * len(hs.SIZES) for m in page.MODELS.values())   # (a) and (b)
    for s in hs.SIZES:                                     # the tooltip of each n gives the value of break_even
        v = hs.break_even(list(hs.DMODEL), [p["gain"] for p in page.series(rows, hs.DPE, s, 512)])
        assert f"n = 512: DPE-based better from d_model ≈ {v:.0f}" in svg


def t_a_missing_gain_takes_out_only_its_marks_in_chart_2():
    rows = dmodel_rows({(hs.DPE, "256x64", 384): dict(GONE, done=3)})
    svg = page.chart_dmodel(rows)
    full = len(hs.SIZES) * len(hs.DMODEL) * 2
    assert marks(svg, "dpe") == full - 2 and marks(svg, "hyb") == full                  # n = 128 and 2048 at one point
    assert svg.count('class="band dpe"') == len(hs.SIZES) - 1                          # no band with a gap in it
    assert svg.count('class="reg dpe"') == len(hs.SIZES) - 1 and svg.count("each n: incomplete") == 1, \
        svg.count("each n: incomplete")
    assert svg.count('class="bl"') == (len(hs.SIZES) - 1) * len(hs.SEQ)


def t_an_edge_break_even_is_a_hollow_mark_at_the_edge():
    over = {(hs.DPE, s, dm): dict(tiles=1) for s in hs.SIZES for dm in hs.DMODEL}      # better at each point
    svg = page.chart_dmodel(dmodel_rows(over))
    assert svg.count('class="bl edge"') == len(hs.SIZES) * len(hs.SEQ) and svg.count('class="ring"') == 0
    assert f"DPE-based better already at d_model {hs.DMODEL[0]}" in svg
    assert page.edge_dm("below") == hs.DMODEL[0] and page.edge_dm("never") == hs.DMODEL[-1]
    assert page.edge_dm(None) is None and page.edge_dm(200.5) == 200.5
    for bad in (100, 900):
        try:
            page.lg_frac(bad, 128, 768)
        except ValueError:
            continue
        raise AssertionError(bad)


def t_decades_hold_each_value():
    """Regression (2026-11-20): log10 of 1000.0000000000001 is 3.0, so the axis ended at 10^3 below the value."""
    for vals in ([1000.0000000000001], [0.25, 1000.0000000000001], [0.09999999999999999, 2.0], [1.0], [0.001, 33.1]):
        lo, hi = page.decades(vals)
        assert 10.0 ** lo <= min(vals) and max(vals) <= 10.0 ** hi and hi > lo, (vals, lo, hi)
        for v in vals:
            page.y_log(v, lo, hi, 0.0, 100.0)                                     # does not raise
    for bad in ([], [0.0], [-1.0], [float("nan")], [float("inf")]):
        try:
            page.decades(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def t_gone_words():
    one = page.gone_words(10, 100, [f"n = {n}: no cycles" for n in hs.SEQ])
    assert len(one) == 1 and ">each n: no cycles<" in one[0], one
    two = page.gone_words(10, 100, ["n = 128: no cycles", "n = 256: running"])
    assert len(two) == 2 and 'y="87.0"' in two[1], two
    heads = page.gone_words(10, 100, ["DPE: no cycles", "Hybrid: running"])
    assert len(heads) == 2
    assert page.gone_words(10, 100, []) == []


def t_each_throughput_has_its_mark():
    rows = fake({(hs.HYB, "512x128", 192): dict(GONE, done=3)})
    svg = page.chart_trend(rows)
    for head, cls in ((hs.DSP, "dsp"), (hs.HYB, "hyb"), (hs.DPE, "dpe")):
        per = sum(1 for r in rows if r["head"] == head and r["inf_s_tile"] is not None)
        drawn = per * (len(hs.SIZES) if head == hs.DSP else 1)                  # the reference is in each row
        assert marks(svg, cls) == drawn, (head, marks(svg, cls), drawn)
    assert svg.count("Hybrid: unavailable") == 1


def t_each_ratio_has_its_mark_on_a_linear_axis():
    # D50: Hybrid ÷ DSP-only and Hybrid ÷ DPE-based, one mark for each value that exists; a missing Hybrid build takes
    # out only the marks of its own panel; the value = ADP of the other head ÷ ADP of Hybrid; y is linear from 0
    rows = fake({(hs.HYB, "512x128", 192): dict(GONE, done=3)})
    svg = page.chart_ratio(rows)
    adp = {(p["head"], p["dpe_size"], p["d_model"], p["n"]): p["adp_tiles_us"] for p in rows}
    for ref, cls in ((hs.DSP, "dsp"), (hs.DPE, "dpe")):
        want = sum(1 for s in hs.SIZES for dm in hs.DMODEL for n in hs.SEQ
                   if adp[(hs.HYB, s, dm, n)] is not None and adp[(ref, hs.NO_XBAR if ref == hs.DSP else s, dm, n)] is not None)
        assert marks(svg, cls) == want == len(hs.SIZES) * len(hs.DMODEL) * len(hs.SEQ) - len(hs.SEQ), (cls, marks(svg, cls))
    assert svg.count("Hybrid ÷ DSP-only: no value") == svg.count("Hybrid ÷ DPE-based: no value") == 1
    assert svg.count('class="one"') == len(hs.SIZES) * len(hs.DMODEL)
    pts = re.findall(r'<g class="pt"[^>]*data-tip="([^"]*)"[^>]*>.*?class="mk (dsp|dpe)" (?:d="M[\d.]+,([\d.]+)|x="[\d.]+" y="([\d.]+)")', svg)
    assert len(pts) == marks(svg, "dsp") + marks(svg, "dpe")
    scale = {}
    for tip, cls, yd, yr in pts:
        name, v = re.match(r"(Hybrid ÷ [\w-]+): ([\d.]+)×", tip).groups()
        n, dm, d = map(int, re.search(r"\((\d+), (\d+), (\d+)\)", tip).groups())
        size = re.search(r"· (\d+)×(\d+)$", tip.split("&#10;")[-1]).group(0)[2:].replace("×", "x")
        ref = hs.DSP if cls == "dsp" else hs.DPE
        assert name == dict(page.RATIOS)[ref]
        want = adp[(ref, hs.NO_XBAR if ref == hs.DSP else size, dm, n)] / adp[(hs.HYB, size, dm, n)]
        assert abs(float(v) - want) < 0.006, (tip, want)
        y = float(yd) + 4.6 if yd else float(yr) + 3.3                    # the centre of the diamond or the square
        r = hs.SIZES.index(size)
        scale.setdefault(r, []).append((want, page.T_BASE + r * page.T_PITCH - y))
    for s in scale.values():                                       # height above the base = k × ratio, to 0.15 px
        k = max(s)[1] / max(s)[0]
        assert all(abs(h - k * v) <= 0.15 for v, h in s), "y is not linear from 0"


def t_tables_have_a_row_for_each_point():
    rows = fake()
    assert page.table_sweep(rows, "gain", "{:.2f}×", hs.SERIES[1:]).count("<tr>") == 1 + 12 * len(hs.DMODEL)
    assert page.table_sweep(rows, "cycles", "{:,}", hs.SERIES).count("<tr>") == 1 + 13 * len(hs.DMODEL)
    parts = page.table_parts(rows)
    per_row = 2 + 1 + len(hs.SEQ)                  # head, crossbar, the area part, a time part for each n
    assert parts.count("<tr>") == 1 + 12 * len(hs.DMODEL), parts.count("<tr>")
    assert parts.count("<td") == len(hs.DMODEL) * (1 + 12 * per_row), parts.count("<td")   # + the d_model cell
    b = [dict(head=h, dpe_size=s, d_model=str(dm), done="3", seeds="11 13 17", fmax_seed_mhz="1 2 3", xbar="1",
              dsp="0", clb="5", mem="2", tiles="20", device="9x9", fmax_mhz="2", vpr_gib="1.5", note="", accepted="")
         for dm in hs.DMODEL for h, s in hs.SERIES]
    tb = page.table_builds(b)
    assert tb.count("<tr>") == 1 + 78 and tb.count("11: 1.0 · 13: 2.0 · 17: 3.0") == 78
    ef = hs.effects(rows)
    te = page.table_effects(ef)                              # P, C and the gain for each crossbar and d_model
    assert te.count("<tr") == 1 + 3 * len(hs.SIZES) * len(hs.DMODEL), te.count("<tr")
    e = next(x for x in ef if (x["dpe_size"], x["d_model"], x["n"]) == ("512x128", 576, 1024))
    assert f'{1 / e["proj"]["area"]:.3g}×' in te and f'{1 / e["core"]["cycles"]:.3g}×' in te and f'{1 / e["gain"]:.3g}×' in te


def fake_split(rows):
    """A time split for each row with cycles: a tenth fill, eight tenths core, the rest drain."""
    return {(r["head"], r["dpe_size"], r["d_model"], r["n"]):
            time_split.split(r["n"], r["cycles"] // 10, r["cycles"] // 10 + r["cycles"] * 8 // 10, r["cycles"])
            for r in rows if r["cycles"] is not None}


def t_win_region_shades_only_where_the_win_line_is_above():
    above = page.win_region([(0, 10), (10, 10)], [(0, 20), (10, 20)])          # a smaller y is higher on the screen
    assert above == [[(0, 10), (10, 10), (10, 20), (0, 20)]], above
    assert page.win_region([(0, 20), (10, 20)], [(0, 10), (10, 10)]) == []       # the win line below: no region
    assert page.win_region([(0, 10), (10, 10)], [(0, 10), (10, 10)]) == []       # the same line: no region
    up = page.win_region([(0, 20), (10, 0)], [(0, 10), (10, 10)])               # it crosses in the middle, then wins
    assert up == [[(5.0, 10.0), (10, 0), (10, 10)]], up
    down = page.win_region([(0, 0), (10, 20)], [(0, 10), (10, 10)])             # it wins, then crosses
    assert down == [[(0, 0), (5.0, 10.0), (0, 10)]], down
    touch = page.win_region([(0, 10), (10, 5)], [(0, 10), (10, 10)])            # equal at one end, above at the other
    assert len(touch) == 1 and len(touch[0]) == 4, touch
    gap = page.win_region([(0, 0), None, (20, 0)], [(0, 9), (10, 9), (20, 9)])  # a missing point: no region next to it
    assert gap == [], gap
    try:
        page.win_region([(0, 0)], [(0, 0), (1, 1)])
    except ValueError:
        return
    raise AssertionError("two lines of a different length must stop")


def regions_expected(ef, size, n):
    """The segments next to each other with both gains, at least one of them above 1 (the DPE-based head below 1 in
    normalized ADP): a shaded region each."""
    g = [next(e["gain"] for e in ef if (e["dpe_size"], e["d_model"], e["n"]) == (size, dm, n)) for dm in hs.DMODEL]
    return sum(1 for a, b in zip(g, g[1:]) if a is not None and b is not None and max(a, b) > 1)


def t_norm_is_the_adp_over_the_dsp_based_choice():
    e = dict(proj=dict(area=10.0, cycles=2.0, clock=1.6, total=32.0), core=dict(area=0.25, cycles=0.8, clock=1.25,
                                                                                 total=0.25), gain=8.0)
    v = page.norm(e)
    p, c, h = v["proj"], v["core"], v["head"]
    assert (p["tiles"], p["cycles"], p["fmax"], p["adp"]) == (0.1, 0.5, 1.6, 1 / 32), p
    assert (c["tiles"], c["cycles"], c["fmax"], c["adp"]) == (4.0, 1.25, 1.25, 4.0), c
    assert abs(h["adp"] - 1 / e["gain"]) < 1e-12 and abs(h["tiles"] * h["cycles"] / h["fmax"] - h["adp"]) < 1e-12, h
    assert abs(p["tiles"] * p["cycles"] / p["fmax"] - p["adp"]) < 1e-12        # ADP = tiles x cycles / Fmax
    assert page.norm(dict(e, core=None, gain=None)) == dict(proj=p, core=None, head=None)
    assert page.norm(dict(e, proj=None, core=None, gain=None)) == dict(proj=None, core=None, head=None)


def t_chart_4_each_line_has_its_marks_and_the_region_follows_the_gain():
    ef = hs.effects(fake())
    svg = page.chart_effects(ef)
    per = len(hs.SIZES) * len(hs.DMODEL) * len(page.E_NS)
    assert marks(svg, "pw") == marks(svg, "cl") == marks(svg, "dpe net") == per, (marks(svg, "pw"), marks(svg, "cl"))
    panels = len(hs.SIZES) * len(page.E_NS)
    assert svg.count('class="tl pw"') == svg.count('class="tl cl"') == svg.count('class="tl dpe net"') == panels
    assert svg.count('class="one"') == panels and "Normalized ADP (DSP-based = 1, log)" in svg
    want = sum(regions_expected(ef, s, n) for s in hs.SIZES for n in page.E_NS)
    assert 0 < want < 5 * panels and svg.count('class="reg dpe wr"') == want, (want, svg.count('class="reg dpe wr"'))
    e = next(x for x in ef if (x["dpe_size"], x["d_model"], x["n"]) == ("512x256", 192, 2048))
    assert f"Projections to crossbars: {1 / e['proj']['total']:.3g}×" in svg
    assert f"Attention core to crossbars: {1 / e['core']['total']:.3g}×" in svg
    assert f"Both (DPE-based): {1 / e['gain']:.3g}×" in svg
    assert "ADP(Hybrid-based 512×64) ÷ ADP(DSP-based)" in svg                 # the R×64 of the row
    assert "ADP(DPE-based 512×256) ÷ ADP(Hybrid-based 512×64)" in svg and "ADP(DPE-based 512×256) ÷ ADP(DSP-based)" in svg
    assert "ADP(DPE-based 128×64) ÷ ADP(Hybrid-based 128×64)" in svg          # C = 64: the same crossbar
    assert f"ratios: tiles {1 / e['core']['area']:.3g} × cycles {1 / e['core']['cycles']:.3g} ÷ Fmax {e['core']['clock']:.3g}" in svg
    assert old_names(svg) == [] and "clock" not in svg and ">n = 128<" in svg and ">n = 2048<" in svg


def t_chart_4_a_missing_value_takes_out_only_its_mark():
    ef = hs.effects(fake({(hs.DPE, "256x64", 384): dict(GONE, done=3)}))     # no attention core, no head there
    svg = page.chart_effects(ef)
    per = len(hs.SIZES) * len(hs.DMODEL) * len(page.E_NS)
    k = len(page.E_NS)
    assert marks(svg, "pw") == per and marks(svg, "cl") == marks(svg, "dpe net") == per - k
    assert svg.count(">d_model 384: attention core no value<") == svg.count(">d_model 384: DPE-based no value<") == k
    ef = hs.effects(fake({(hs.DSP, hs.NO_XBAR, 192): dict(GONE, done=3)}))   # DSP-only: no projections, no head at 192
    svg = page.chart_effects(ef)
    gone = len(hs.SIZES) * len(page.E_NS)
    assert marks(svg, "pw") == marks(svg, "dpe net") == per - gone and marks(svg, "cl") == per
    assert svg.count(">d_model 192: projections no value<") == gone
    want = sum(regions_expected(ef, s, n) for s in hs.SIZES for n in page.E_NS)
    assert svg.count('class="reg dpe wr"') == want, (want, svg.count('class="reg dpe wr"'))


def t_log_ticks():
    assert page.log_ticks(0.077, 43.0) == [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
    assert page.log_ticks(1.0, 1.0001) == [1.0] and page.log_ticks(0.5, 0.9) == []
    assert page.log_ticks(0.003, 0.0031) == [0.003]                 # 3 x 10^-3, no float drift
    for bad in ((0.0, 1.0), (-1.0, 1.0), (2.0, 1.0), (1.0, 1.0), (float("nan"), 1.0), (1.0, float("inf"))):
        try:
            page.log_ticks(*bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def old_names(text):
    """The head names of charts 1 to 3 in a text of chart 4 or 5 (D37): DSP-only, and Hybrid without -based."""
    return re.findall(r"DSP-only|Hybrid(?!-based)", text)


def t_formula_names_the_heads_and_the_crossbars_of_the_point():
    e = dict(dpe_size="512x256", base="512x64")
    assert page.formula(e, "proj") == "ADP(Hybrid-based 512×64) ÷ ADP(DSP-based)"
    assert page.formula(e, "core") == "ADP(DPE-based 512×256) ÷ ADP(Hybrid-based 512×64)"
    assert page.formula(e, "head") == "ADP(DPE-based 512×256) ÷ ADP(DSP-based)"
    e = dict(dpe_size="64x64", base="64x64")                                  # the smallest crossbar, C = 64
    assert page.formula(e, "core") == "ADP(DPE-based 64×64) ÷ ADP(Hybrid-based 64×64)"
    try:
        page.formula(e, "gain")
    except KeyError:
        pass
    else:
        raise AssertionError("a line that chart 4 does not have must stop")


def t_charts_4_and_5_use_the_new_names_and_charts_1_to_3_keep_theirs():
    rows = fake()
    ts = fake_split(rows)
    leg = page.legend_effects()
    assert "Projections to crossbars: Hybrid-based ÷ DSP-based" in leg
    assert "Attention core to crossbars: DPE-based ÷ Hybrid-based" in leg
    assert "Both (DPE-based): DPE-based ÷ DSP-based = green × pink" in leg
    assert "ADP of one whole head ÷ ADP of another whole head" in leg and "ADP(" not in leg and "R×" not in leg
    heads = page.table_heads45()                                             # D48: which part runs where
    assert heads.count("<tr>") == 4 and [h in heads for h in ("DSP-based", "Hybrid-based", "DPE-based")] == [True] * 3
    assert heads.index("Hybrid-based") < heads.index("R×64") < heads.index("DPE-based") < heads.index("R×C")
    assert "ACAM softmax" in heads.split("DPE-based", 1)[1] and "ACAM" not in heads.split("DPE-based", 1)[0]
    te = page.table_effects(hs.effects(rows))
    for text in (leg, te, page.legend_core(), page.table_core(rows, ts)):
        assert old_names(text) == [], old_names(text)
    tc = page.table_core(rows, ts)
    assert all(f'<span class="v {c}">{n}</span>' in tc for c, n in (("dsp", "DSP-based"), ("hyb", "Hybrid-based"),
                                                                       ("dpe", "DPE-based")))
    assert "DSP-only better" in page.legend_map() and "Hybrid-based" not in page.legend_trend()   # charts 1 to 3
    assert '<span class="v hyb">Hybrid</span>' in page.table_builds([dict(
        head=h, dpe_size=s, d_model=str(dm), done="3", seeds="11", fmax_seed_mhz="1", xbar="1", dsp="0", clb="5",
        mem="2", tiles="20", device="9x9", fmax_mhz="2", vpr_gib="1.5", note="", accepted="")
        for dm in hs.DMODEL for h, s in hs.SERIES])


def t_chart_5_a_bar_for_each_head_and_crossbar_and_the_dsp_line():
    rows = fake()
    ts = fake_split(rows)
    svg = page.chart_core(rows, ts)
    assert marks(svg, "dpe") == marks(svg, "hyb") == len(hs.SIZES) and svg.count('class="ref dsp"') == 1
    r = hs.core(rows, ts)
    for size in hs.SIZES:
        for head in (hs.DPE, hs.HYB):
            v = r[(head, size)]
            assert f">{page.num2(v['density'])}</text>" in svg and f"{v['density']:.1f} GOPS per 1k tiles" in svg
    assert f"DSP-based {page.num2(r[(hs.DSP, hs.NO_XBAR)]['density'])}<" in svg and svg.count(">C = 64<") == 4
    assert old_names(svg) == [] and "Hybrid-based 512×128: the attention core" in svg
    assert "Throughput density (GOPS per 1k tiles)" in svg and "scores" not in svg
    assert page.num2(57.14) == "57" and page.num2(7.649) == "7.6" and page.num2(9.96) == "10.0"
    del ts[(hs.HYB, "512x128", 768, 2048)]                  # a split missing at another d_model: the bar stays
    assert marks(page.chart_core(rows, ts), "hyb") == len(hs.SIZES)
    del ts[(hs.HYB, "512x128", 128, 2048)]                  # no split at the first d_model: only that bar goes
    gone = page.chart_core(rows, ts)
    assert marks(gone, "hyb") == len(hs.SIZES) - 1 and marks(gone, "dpe") == len(hs.SIZES)
    assert gone.count(">no value<") == 1
    nf = fake({(hs.DPE, "64x64", 128): dict(GONE, done=3)})  # no Fmax at the first d_model: only that bar goes
    gone = page.chart_core(nf, fake_split(nf))
    assert marks(gone, "dpe") == len(hs.SIZES) - 1 and gone.count(">no value<") == 1
    assert page.table_core(rows, fake_split(rows)).count("<tr>") == 1 + len(hs.SERIES)


def t_the_page_has_no_turning_point():
    rows = fake()
    block = page.head_block([dict(head=h, dpe_size=s, d_model=str(dm), done="3", seeds="11 13 17", fmax_seed_mhz="1 2 3",
                                  note="", accepted="") for dm in hs.DMODEL for h, s in hs.SERIES], rows, fake_split(rows))
    assert "urning" not in block and "ADP ÷ DSP-only" not in block, "an old chart is in the block"
    assert block.count('<figure class="chart">') == 6 and "Gain over the DSP-only head" in block
    order = [block.index(h) for h in ("FLOPs share and throughput", "Throughput per area in", "Hybrid ÷ DSP-only = ADP",
                                      "Normalized ADP of DPE-based", "Attention core: throughput density")]
    assert order == sorted(order), order                   # the ratio figure after chart 3 (D50), then charts 4 and 5
    assert 'type="radio"' not in block and "Where the time goes" not in block and "Fill · core" not in block
    assert "three steps" not in block and "Step 1" not in block
    assert "scores per clock cycle" not in block and "move to" not in block and "as wide as" not in block


def t_experiments_name_the_accepted_seeds():
    b = [dict(head=h, dpe_size=s, d_model=str(dm), done="3", accepted="") for dm in hs.DMODEL for h, s in hs.SERIES]
    b[5]["accepted"] = "17"
    text = page.experiments_block(b)
    assert f'{b[5]["head"]} {page.times(b[5]["dpe_size"])} d_model {b[5]["d_model"]} (seed 17)' in text
    assert "78 at n = 2048, 3 seeds each; 78 done" in text and "Running:" not in text
    assert "in the mean in its place: DPE-based 512×128 d_model 576 (seed 19)." in text, text   # D27, 2026-11-20
    assert "Gain of a head" in text and "urning" not in text
    b[0]["done"] = "2"
    assert "77 done" in page.experiments_block(b) and "Running:" in page.experiments_block(b)


def t_put_and_style_change_only_their_blocks():
    t = "a <!-- gen:head -->\nold\n<!-- /gen:head --> z /* /chart:css */ end"
    u = page.put(t, "head", "new")
    assert u == "a <!-- gen:head -->\nnew\n<!-- /gen:head --> z /* /chart:css */ end", u
    s = page.style(u)
    assert page.style(s) == s and s.count("/* trend:css */") == 1 and s.endswith("/* /chart:css */ end")
    assert ".tl.dash" in s and ".reg.dpe" in s and ".mk.edge" not in s and ".tl.dpe.d5" not in s
    assert "--c-pw" in s and ".tl.cl" in s and ".tl.net" in s and "hatch" not in s and ".fc" not in s and "#t6-" not in s
    assert ".pick" not in s and "--c-s1" not in s
    for bad in ("no markers", "<!-- /gen:head --> <!-- gen:head -->", "<!-- gen:head --><!-- gen:head --><!-- /gen:head -->"):
        try:
            page.put(bad, "head", "x")
        except ValueError:
            continue
        raise AssertionError(bad)


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((k, v) for k, v in globals().items() if k.startswith("t_")):
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as e:
            fails += 1
            print(f"FAIL {name}: {e}")
        except (Exception, SystemExit) as e:        # noqa: BLE001  (a crash or a stop is a failure of the test)
            fails += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if fails else 0)
