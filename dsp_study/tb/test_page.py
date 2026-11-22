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


def t_the_page_has_no_turning_point():
    rows = fake()
    block = page.head_block([dict(head=h, dpe_size=s, d_model=str(dm), done="3", seeds="11 13 17", fmax_seed_mhz="1 2 3",
                                  note="", accepted="") for dm in hs.DMODEL for h, s in hs.SERIES], rows)
    assert "urning" not in block and "ADP ÷ DSP-only" not in block, "an old chart is in the block"
    assert block.count('<figure class="chart">') == 3 and "Gain over the DSP-only head" in block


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
