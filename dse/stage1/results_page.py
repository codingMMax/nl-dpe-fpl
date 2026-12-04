#!/usr/bin/env python3
"""results_page.py — the DSE results pages, one per view:
  adp/dse_results.html        latency vs area (user, 2026-10-16) per family and across the families, from dse/stage1/rank.py's
                              adp/latency_area.json and dse/stage1/plot_dse.py's dse_la_{fc,attention}.png, dse_adp_cross.png
                              and dse_critical_path.png (published beside the page); EDAP against ADP per family, from
                              edap/ranking_*.json; the critical path from dse/stage1/config_table.py's critical_path.json; each
                              family's reading (why its front, experiment.md §8-9) from dse/stage1/breakdown.py's breakdown.json
  edap/dse_results_edap.html  the earlier EDAP page (not published), from edap/ranking_*.json and its figures
The raw data only: Fmax = the mean of the VTR seeds that routed (seed_note names any build with fewer than the 3).
Usage: python3 dse/stage1/results_page.py      (then publish the ADP page with its four PNGs)
       python3 dse/stage1/results_page.py --self-test      (span and narrow_leads on adversarial inputs; the tile steps)
"""
from __future__ import annotations

import json
import math
import statistics as st
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sim"))
from dse.stage1 import data  # noqa: E402
from dse.space import CONFIGS  # noqa: E402
from legacy.platform import area  # noqa: E402

RESULTS = data.RESULTS             # dse/results/stage1, or DSE_RESULTS (a rehearsal on a scratch copy of the tables)
EDAP = RESULTS / "edap"            # the earlier view: energy x delay x area product ranking
ADP = RESULTS / "adp"              # the current view: latency vs area per family, area-delay product across them


def cx(c: str) -> str:
    return c.replace("x", " × ")


def counts() -> dict:
    """The pages' counts and ranges, from the priced tables (dse/stage1/data.py)."""
    at, fc = data.attentionRows(), data.fcRows()
    diff = [r for r in at if r["mem_check"] == "DIFFERS"]
    dev = [int(r["mem_blocks"]) - int(r["mem_blocks_model"]) for r in diff]          # VPR's count minus the model's
    rel = [100 * (int(r["mem_blocks"]) / int(r["mem_blocks_model"]) - 1) for r in diff if int(r["mem_blocks_model"])]
    return dict(nAt=len(at), nFc=len(fc), nCfg=len(CONFIGS), nShapes=len({r["shape"] for r in at}),
                nFcShapes=len({data.fcWorkload(r) for r in fc}), nMem=len(diff),
                nBelow=sum(d < 0 for d in dev), nAbove=sum(d > 0 for d in dev),
                devLo=min(dev, default=0), devHi=max(dev, default=0), relLo=min(rel, default=0.0),
                relHi=max(rel, default=0.0),
                fmaxLo=min(float(r["fmax_mhz"]) for r in at), fmaxHi=max(float(r["fmax_mhz"]) for r in at))


def memory_note(k: dict) -> str:
    """The sentence on VPR's memory-block count against the simulator's prediction, from the data."""
    if not k["nMem"]:
        return "VPR's memory-block count equals the simulator's prediction on every attention build."
    return (f"On {k['nMem']} of the {k['nAt']} attention builds VPR's memory-block count differs from the simulator's "
            f"prediction ({k['nBelow']} below it, {k['nAbove']} above, by {k['devLo']:+d} to {k['devHi']:+d} blocks, "
            f"{k['relLo']:+.0f} to {k['relHi']:+.0f} %); the area uses VPR's count.")


def seed_note() -> str:
    """Fmax's seeds, naming every build whose Fmax is not the mean of the three (dse/stage1/data.py seedExceptions)."""
    ex = data.seedExceptions()
    if not ex:
        return "Fmax is the mean of the three VTR seeds on every build."
    listed = lambda s: s[0] if len(s) == 1 else f"{', '.join(s[:-1])} and {s[-1]}"  # noqa: E731
    one = [f"{lab}, {'seed ' + got[0] + ' alone' if len(got) == 1 else 'seeds ' + listed(got)} ("
           + "; ".join(f"seed{'s' if len(s) > 1 else ''} {listed(s)} {r}" for r, s in why.items()) + ")"
           for _, lab, got, why in ex]
    return (f"Fmax is the mean of the three VTR seeds on every build except {'one' if len(ex) == 1 else len(ex)}: "
            + "; ".join(one) + ".")


def seed_lede() -> str:
    n = len(data.seedExceptions())
    return ("Fmax is the mean of the three seeds." if not n else
            f"Fmax is the mean of the three VTR seeds on every build but {'one' if n == 1 else n}, whose seeds "
            "are named in the notes.")


TILES = ("Crossbar tiles by the row-parallel rule (2026-10-22; experiment.md §5.1): R data pins in and C out, the "
         "height from the pins (60 per tile row), the width from the logic plus COFFE's local input crossbar, every "
         "cell one CLB tile with its routing. The logic (2026-10-27): the cells, the ACAM, R input-buffer bits and "
         "8C output-buffer bits, no DAC. That change took 512×128's tile from 3 columns of 9 rows to 2. Its builds were "
         "placed and routed on the 3-column tile, and its CLB, memory and Fmax come from those runs.")


def tile_steps(R: int, C: int) -> dict:
    """An R x C crossbar's tile built up step by step (user, 2026-10-28; experiment.md §5.1): the logic alone, plus
    COFFE's local input crossbar (the block area the arch XML carries), then whole columns of the pin-set height (the
    tile of the DSE and the XMLs). Areas in CLB tiles (one tile with its routing, 2239 um^2); the pins set the height
    H at every step, so only the width W moves."""
    cell = area.MWTA_PER_CELL * area.MWTA_UM2
    logic, xbar = area.logicAreaUm2(R, C), area.localCrossbarUm2(R)
    wLogic, h = area.tileShape(R + area.TILE["control_pins"], C + area.TILE["status_pins"], logic / area.MWTA_UM2)
    w, _ = area.footprint(R, C)
    return dict(h=h, wLogic=wLogic, w=w, logic=logic / cell, block=(logic + xbar) / cell,
                xbarPct=100 * xbar / logic, finalPct=100 * (w * h * cell / logic - 1))


def tile_section() -> str:
    """The crossbar tile area per config, step by step (user, 2026-10-28: before the rankings)."""
    ts = {c: tile_steps(*(int(v) for v in c.split("x"))) for c in CHART_ORDER}

    def hw(h: int, w: int) -> str:
        return f"{h} × {w}"
    body = "".join(f'<tr><td>{cx(c)}</td><td>{s["logic"]:.2f} → {hw(s["h"], s["wLogic"])}</td>'
                   f'<td>{s["xbarPct"]:.1f} %</td><td>{s["block"]:.2f} → {hw(s["h"], s["w"])}, +{s["xbarPct"]:.1f} %</td>'
                   f'<td>{hw(s["h"], s["w"])} = {s["h"] * s["w"]}, +{s["finalPct"]:.0f} %</td></tr>' for c, s in ts.items())
    lx = area.TILE["local_crossbar_um2"]
    lo, hi = (f(ts, key=lambda c: ts[c]["xbarPct"]) for f in (min, max))
    moved = [c for c, s in ts.items() if s["wLogic"] != s["w"]]
    moved_txt = (" It changes the tile's shape only at " + listed(
        [f'{cx(c)} ({hw(ts[c]["h"], ts[c]["wLogic"])} → {hw(ts[c]["h"], ts[c]["w"])})' for c in moved])
        + "; everywhere else it fits in the slack of the logic-only tile." if moved else " It changes no tile's shape.")
    need = "; ".join(f'{cx(c)} needs {ts[c]["block"] / ts[c]["h"]:.2f} columns of {ts[c]["h"]} rows and gets '
                     f'{ts[c]["w"]} (+{ts[c]["finalPct"]:.0f} % over its logic)'
                     for c in sorted(ts, key=lambda c: -ts[c]["finalPct"])[:2])
    return f"""<section aria-labelledby="h_tiles">
  <h2 id="h_tiles">Crossbar tile area, step by step</h2>
  <p class="lede">Each crossbar's FPGA tile, built up from its logic. Areas are in CLB tiles: area ÷ 2239 µm², one CLB tile with its routing. H × W is rows × columns of the FPGA grid. The pins set H = ⌈max(R + 7, C + 5) / 60⌉ (60 pins per tile row) at every step, so only W changes. +% is against the logic-only area.</p>
  <div class="tablewrap"><table id="t_tiles" class="ranks"><thead><tr><th>R × C</th><th>logic only: tiles → H × W</th><th>local crossbar, % of the logic</th><th>+ local crossbar (the XML's block area): tiles → H × W</th><th>final tile (DSE, XMLs): H × W = cells</th></tr></thead><tbody>{body}</tbody></table></div>
  <p class="legend muted">The local input crossbar (COFFE, R + 7 inputs) depends on R only: {" / ".join(f"{v:,.0f}" for v in lx.values())} µm² at R = {" / ".join(lx)}. It is {ts[lo]["xbarPct"]:.1f} % of the logic at {cx(lo)} and {ts[hi]["xbarPct"]:.1f} % at {cx(hi)}.{moved_txt} The last step rounds the block up to whole columns of the pin-set height, which costs the tall, narrow arrays most: {need}.</p>
</section>
"""


def png_size(name: str) -> tuple:
    """(width, height) of a figure, found in the ADP or the EDAP folder (the file names differ between the two)."""
    path = next(d / name for d in (ADP, EDAP) if (d / name).exists())
    return struct.unpack(">II", path.read_bytes()[16:24])


def family_table(res: dict, tid: str) -> str:
    rows = "".join(f'<tr{" class=\"top\"" if c["rank"] == 1 else ""}><td>{c["rank"]}</td><td>{cx(c["config"])}</td>'
                   f'<td>{c["G_EDAP"]:.3f}</td><td>{c["G_E"]:.2f}</td><td>{c["G_D"]:.2f}</td>'
                   f'<td>{c["G_A"]:.2f}</td></tr>' for c in res["configs"])
    return (f'<div class="tablewrap"><table id="{tid}"><thead><tr><th>#</th><th>R × C</th><th>G<sub>EDAP</sub></th>'
            f'<th title="energy ÷ the worst">G<sub>E</sub></th><th title="latency ÷ the worst">G<sub>D</sub></th>'
            f'<th title="area ÷ the worst">G<sub>A</sub></th></tr></thead><tbody>{rows}</tbody></table></div>')


def cross_table(cr: dict, tid: str = "t_cross") -> str:
    rows = "".join(f'<tr{" class=\"top\"" if c["rank"] == 1 else ""}><td>{c["rank"]}</td><td>{cx(c["config"])}</td>'
                   f'<td>{c["G_FC"]:.3f}</td><td>{c["G_ATT"]:.3f}</td>'
                   f'<td>{c["d"]:.3f}</td><td>{"yes" if c["front"] else ""}</td></tr>' for c in cr["configs"])
    return (f'<div class="tablewrap"><table id="{tid}"><thead><tr><th>#</th><th>R × C</th><th>FC G<sub>EDAP</sub></th>'
            '<th>attention G<sub>EDAP</sub></th><th>d</th><th>front</th>'
            f'</tr></thead><tbody>{rows}</tbody></table></div>')


def figure(fid: str, title: str, img: str, alt: str, caption: str) -> str:
    w, h = png_size(img)
    return (f'<section aria-labelledby="h_{fid}">\n  <div class="fighead"><h2 id="h_{fid}">{title}</h2>'
            f'<button class="zoom" id="z_{fid}" type="button" aria-controls="m_{fid}" aria-pressed="false">Zoom in'
            f'</button></div>\n  <figure><div class="mat" id="m_{fid}"><img src="{img}" alt="{alt}" width="{w}" '
            f'height="{h}"></div>\n  <figcaption class="muted">{caption}</figcaption></figure>\n')


CSS = """
/* Layout: one reading column for text; figures run full width on white plot-paper mats; the two family summaries sit side by side and stack on phones */
:root {
  --bg: #f3f6f6; --surface: #ffffff; --fg: #1b2525; --muted: #586a69; --rule: #d3dcdb;
  --accent: #0a6a65; --accent-soft: #dfefed; --paper: #ffffff;
  --display: "IBM Plex Sans Condensed", "Arial Narrow", "Helvetica Neue", sans-serif;
  --body: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #0f1717; --surface: #162121; --fg: #e2eaea; --muted: #9db0ae; --rule: #2a3a39;
  --accent: #5ec7be; --accent-soft: #1b3533; color-scheme: dark; } }
:root[data-theme="dark"] {
  --bg: #0f1717; --surface: #162121; --fg: #e2eaea; --muted: #9db0ae; --rule: #2a3a39;
  --accent: #5ec7be; --accent-soft: #1b3533; color-scheme: dark; }
body { background: var(--bg); color: var(--fg); font-family: var(--body); font-size: 15px; line-height: 1.55; }
.wrap { max-width: none; margin: 0; display: grid; gap: 40px; padding-block: 28px 56px;
  padding-left: max(24px, env(safe-area-inset-left, 0px)); padding-right: max(24px, env(safe-area-inset-right, 0px)); }
header { display: grid; gap: 10px; }
.eyebrow { font-family: var(--mono); font-size: 12px; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); margin: 0; }
h1 { font-family: var(--display); font-weight: 600; font-size: clamp(28px, 4.2vw, 40px); line-height: 1.1; margin: 0; text-wrap: balance; }
h2 { font-family: var(--display); font-weight: 600; font-size: 22px; margin: 0; text-wrap: balance; }
p { margin: 0; }
.lede { max-width: none; }
.muted { color: var(--muted); }
.families { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 340px), 1fr)); gap: 20px; }
.family { background: var(--surface); border: 1px solid var(--rule); border-radius: 6px; padding: 18px 18px 14px; display: grid; gap: 12px; min-width: 0; }
.winner { display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px 14px; }
.winner .cfg { font-family: var(--mono); font-weight: 500; font-size: 30px; color: var(--accent); font-variant-numeric: tabular-nums; }
.winner .g { font-family: var(--mono); font-size: 15px; }
.tablewrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-family: var(--mono); font-size: 13px; font-variant-numeric: tabular-nums; }
th { font-weight: 500; color: var(--muted); text-align: right; padding: 4px 8px; border-bottom: 1px solid var(--rule); white-space: nowrap; }
td { text-align: right; padding: 4px 8px; border-bottom: 1px solid var(--rule); white-space: nowrap; }
th:nth-child(-n+2), td:nth-child(-n+2) { text-align: left; }
table.ranks th:nth-child(n+2), table.ranks td:nth-child(n+2) { text-align: right; }
tr.top td { background: var(--accent-soft); color: var(--fg); font-weight: 500; }
.legend { font-size: 13px; }
section { display: grid; gap: 14px; min-width: 0; }
.fighead { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 8px 16px; }
figure { margin: 0; display: grid; gap: 10px; min-width: 0; }
.mat { background: var(--paper); border: 1px solid var(--rule); border-radius: 4px; padding: 10px; overflow-x: auto; }
.mat img { display: block; width: auto; max-width: 100%; height: auto; margin-inline: auto; }
.mat.full img { max-width: none; }
figcaption { font-size: 14px; }
button.zoom { font: 500 13px var(--body); color: var(--fg); background: var(--surface); border: 1px solid var(--rule); border-radius: 4px; padding: 5px 12px; cursor: pointer; }
button.zoom:hover { border-color: var(--accent); }
button.zoom:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.notes { display: grid; gap: 6px; font-size: 14px; }
code { font-family: var(--mono); font-size: 13px; overflow-wrap: anywhere; }
"""

SCRIPT = """
document.querySelectorAll("button.zoom").forEach(function (b) {
  b.addEventListener("click", function () {
    var mat = document.getElementById(b.getAttribute("aria-controls"));
    var on = mat.classList.toggle("full");
    b.setAttribute("aria-pressed", on ? "true" : "false");
    b.textContent = on ? "Fit to width" : "Zoom in";
  });
});
"""


def la_table(rows: list, tid: str) -> str:
    body = "".join(f'<tr{" class=\"top\"" if c["front"] else ""}><td>{cx(c["config"])}</td><td>{c["G_A"]:.3f}</td>'
                   f'<td>{c["G_D"]:.3f}</td><td>{c["G_E"]:.3f}</td>'
                   f'<td>{"yes" if c["front"] else ""}</td></tr>' for c in rows)
    return (f'<div class="tablewrap"><table id="{tid}"><thead><tr><th>R × C</th><th>G<sub>A</sub> area</th>'
            f'<th>G<sub>D</sub> latency</th><th>G<sub>E</sub> energy</th><th>front</th></tr></thead><tbody>{body}'
            f'</tbody></table></div>')


def la_section(fid: str, title: str, img: str, alt: str, caption: str, rows: list, note: str = "") -> str:
    return figure(fid, title, img, alt, caption) + "  " + la_table(rows, f"t_{fid}") + "\n" + note + "</section>\n"


CHART_ORDER = [f"{r}x{c}" for r in sorted({r for r, _ in CONFIGS}) for c in sorted({c for _, c in CONFIGS})
               if (r, c) in CONFIGS]                                   # the figures' x axis: by R, then C


def count(v: float) -> str:
    return f"{v:,.0f}" if v >= 100 or v == 0 else f"{v:.1f}"


def resource_table(fam: dict, tid: str, nw: int) -> str:
    """Each config's resource counts (dse/stage1/breakdown.py `resources`, user 2026-10-27): the geometric mean over the
    family's workloads of VPR's CLBs, crossbars (DPEs) and memory blocks (BRAMs), in the figures' order."""
    body = "".join(f'<tr><td>{cx(c)}</td><td>{count(fam[c]["resources"]["clb"])}</td>'
                   f'<td>{count(fam[c]["resources"]["dpe"])}</td>'
                   f'<td>{count(fam[c]["resources"]["bram"])}</td></tr>' for c in CHART_ORDER)
    names = {"clb": "CLBs", "dpe": "DPEs", "bram": "BRAMs"}
    none = [k for k in names if all(fam[c]["resources"][k] == 0 for c in CHART_ORDER)]
    absent = [k for k in names if k not in none and any(k in fam[c]["resources"]["absent"] for c in CHART_ORDER)]
    tail = "".join(f" No build of this family uses {names[k]}." for k in none)
    if absent:
        tail += f" A count that is 0 on some workload ({', '.join(names[k] for k in absent)}) has a geometric mean of 0."
    return (f'  <div class="tablewrap"><table id="{tid}" class="ranks"><thead><tr><th>R × C</th><th>CLBs</th>'
            f'<th>DPEs (crossbars)</th><th>BRAMs</th></tr></thead><tbody>{body}</tbody></table>'
            f'</div>\n  <p class="legend muted">Resources per config: the geometric mean over the {nw} workloads of '
            f"VPR's counts.{tail}</p>\n")


def front_caption(rows: list) -> str:
    """(a) of a family figure: one front config, or the front from the smallest area to the lowest latency."""
    n = sum(1 for c in rows if c["front"])
    if n == 1:
        return f"Pareto front: {front_text(rows)}, the smallest area and the lowest latency at once."
    return f"Pareto front, from the smallest area to the lowest latency: {front_text(rows)}."


def bold_caption(rows: list) -> str:
    return "Front config in bold." if sum(1 for c in rows if c["front"]) == 1 else "Front configs in bold."


def front_text(rows: list, key: str = "G_A") -> str:
    fr = [c for c in rows if c["front"]]
    return ", ".join(cx(c["config"]) for c in sorted(fr, key=lambda c: c[key]))


def span(v: list, fmt: str) -> str:
    """The values' range in one format, one value where the two ends print alike."""
    lo, hi = format(min(v), fmt), format(max(v), fmt)
    return lo if lo == hi else f"{lo}–{hi}"


def narrow_leads(g: dict, byC: dict) -> bool:
    """True when the window widths' score ranges are disjoint and ordered by C (byC narrowest first, more than one
    width): every config of a narrower window scores lower than every config of a wider one."""
    Cs = list(byC)
    return len(Cs) > 1 and all(max(g[c] for c in byC[a]) < min(g[c] for c in byC[b]) for a, b in zip(Cs, Cs[1:]))


def fc_reading() -> str:
    """Why FC's front is where it is (experiment.md §8.1, §9.3): every build is one pass, so the latency follows Fmax,
    and fewer, larger tiles take less area."""
    fcb = json.loads((RESULTS / "breakdown.json").read_text())["fc"]
    la = {c["config"]: c for c in json.loads((ADP / "latency_area.json").read_text())["fc"]["configs"]}
    T = [int(r["T_cycles"]) for r in data.fcRows()]
    small, large = CP_ORDER[0], CP_ORDER[-1]
    spread = lambda k: 100 * (max(fcb[c][k] for c in fcb) / min(fcb[c][k] for c in fcb) - 1)  # noqa: E731
    return f"""  <div class="notes">
    <p><b>Reading.</b> Every FC build is one pass of {min(T)}–{max(T)} cycles, so the latency differs mostly through Fmax: across the configs the mean cycles vary by {spread('cycles'):.0f} % and the mean Fmax by {spread('fmax_mhz'):.0f} %, from {fcb[small]['fmax_mhz']:.0f} MHz at {cx(small)} ({fcb[small]['crossbars']:.3g} crossbars on average) to {fcb[large]['fmax_mhz']:.0f} MHz at {cx(large)} ({fcb[large]['crossbars']:.3g}). The fewer, larger tiles also take less area: G<sub>A</sub> {la[small]['G_A']:.2f} at {cx(small)}, {la[large]['G_A']:.2f} at {cx(large)}.</p>
  </div>
"""


def att_reading() -> str:
    """The head by window width I = C (experiment.md §8.2, §9.2): a wider window cuts the cycles, but the CLBs grow with
    I and Fmax falls, so by ADP the narrowest window leads."""
    at = json.loads((RESULTS / "breakdown.json").read_text())["attention"]
    la = json.loads((ADP / "latency_area.json").read_text())
    cs, g = {c["config"]: c for c in la["attention"]["configs"]}, la["adp"]["attention"]["G_ADP"]
    byC = {C: [c for c in CP_ORDER if c.endswith(f"x{C}")] for C in sorted({int(c.split("x")[1]) for c in CP_ORDER})}
    clb = {C: st.mean(at[c]["clb_count"] for c in cc) for C, cc in byC.items()}
    rows = "".join(
        f"<tr><td>{C}</td><td>{len(cc)}</td><td>{st.mean(at[c]['cycles'] for c in cc) / 1000:.1f}k</td>"
        f"<td>{span([at[c]['clb_count'] / 1000 for c in cc], '.1f')}k</td>"
        f"<td>{span([at[c]['fmax_mhz'] for c in cc], '.0f')}</td><td>{span([cs[c]['G_D'] for c in cc], '.2f')}</td>"
        f"<td>{span([cs[c]['G_A'] for c in cc], '.2f')}</td><td>{span([g[c] for c in cc], '.3f')}</td></tr>"
        for C, cc in byC.items())
    Cs, best = list(byC), min(g, key=g.get)
    steps = ", then ".join(f"×{clb[b] / clb[a]:.1f} from C = {a} to {b}" for a, b in zip(Cs, Cs[1:]))
    end = (f"Each step in C costs more area than it saves in latency, so by G<sub>ADP</sub> every C = {Cs[0]} config "
           f"beats every other config, {cx(best)} first ({g[best]:.3f})." if narrow_leads(g, byC) else
           f"By G<sub>ADP</sub> {cx(best)} is best ({g[best]:.3f}).")
    return f"""  <div class="tablewrap"><table class="ranks" id="t_att_c"><thead><tr><th>C = I</th><th>configs</th><th>cycles</th><th>CLBs</th><th>Fmax, MHz</th><th>G<sub>D</sub> latency</th><th>G<sub>A</sub> area</th><th>G<sub>ADP</sub></th></tr></thead><tbody>{rows}</tbody></table></div>
  <p class="legend muted">The configs by window width I = C. Cycles: the mean over the shapes and the configs; CLBs and Fmax: the range of the config means, each a mean over the shapes; the scores: the range over the configs.</p>
  <div class="notes">
    <p><b>Reading.</b> A wider window cuts the head's cycles, but the soft logic follows the datapath width I: the CLB count grows {steps} (config means), and Fmax falls, so the latency falls less than the cycles. {end}</p>
  </div>
"""


def adp_table(rows: list, tid: str = "t_cross") -> str:
    body = "".join(f'<tr{" class=\"top\"" if c["front"] else ""}><td>{c["rank"]}</td><td>{cx(c["config"])}</td>'
                   f'<td>{c["G_FC"]:.3f}</td><td>{c["G_ATT"]:.3f}</td><td>{c["d"]:.3f}</td>'
                   f'<td>{c["G_E_FC"]:.3f}</td><td>{c["G_E_ATT"]:.3f}</td>'
                   f'<td>{"yes" if c["front"] else ""}</td></tr>' for c in rows)
    return (f'<div class="tablewrap"><table id="{tid}"><thead><tr><th>#</th><th>R × C</th><th>FC G<sub>ADP</sub></th>'
            '<th>attention G<sub>ADP</sub></th><th>d</th><th>FC G<sub>E</sub></th><th>attention G<sub>E</sub></th>'
            f'<th>front</th></tr></thead><tbody>{body}</tbody></table></div>')


def geo_rows(cross: list) -> list:
    """The cross-family score (user, 2026-10-28; experiment.md §5): g = sqrt(G_ADP in FC x G_ADP in attention), the
    geometric mean of the two scores, each family weighted 1/2; rows by g, ties by name."""
    if not cross:
        raise ValueError("no config")
    rows = [dict(config=c["config"], fc=c["G_FC"], att=c["G_ATT"], g=math.sqrt(c["G_FC"] * c["G_ATT"]), d=c["d"],
                 front=c["front"]) for c in cross]
    return sorted(rows, key=lambda r: (r["g"], r["config"]))


def flip_weight(a: dict, b: dict) -> float | None:
    """FC's weight w at which a and b tie on G_FC^w x G_ATT^(1 - w): above it the one better in FC wins, below it the
    one better in attention; None when one is at least as good in both (no weight flips them)."""
    lf, lt = math.log(a["fc"] / b["fc"]), math.log(a["att"] / b["att"])
    if (lf < 0) == (lt < 0) or lf == 0 or lt == 0:
        return None
    return lt / (lt - lf)


def geo_table(cross: list, nfc: int, nat: int, tid: str = "t_geo") -> str:
    """g's ranking, how it is computed, and how the pick depends on FC's weight (user, 2026-10-28)."""
    rows = geo_rows(cross)
    dRank = {c["config"]: k + 1 for k, c in enumerate(sorted(cross, key=lambda c: c["d"]))}
    body = "".join(f'<tr{" class=\"top\"" if k == 0 else ""}><td>{k + 1}</td><td>{cx(r["config"])}</td>'
                   f'<td>{r["fc"]:.3f}</td><td>{r["att"]:.3f}</td><td>{r["g"]:.3f}</td>'
                   f'<td>{dRank[r["config"]]}</td><td>{"yes" if r["front"] else ""}</td></tr>' for k, r in enumerate(rows))
    a, b = rows[0], rows[1]
    w = flip_weight(a, b)
    wl = nfc / (nfc + nat)
    perWl = {r["config"]: r["fc"] ** wl * r["att"] ** (1 - wl) for r in (a, b)}
    if w is None:
        flip = f"{cx(a['config'])} beats {cx(b['config'])} at any weight."
    else:
        hi, lo = (a, b) if a["fc"] < b["fc"] else (b, a)
        flip = (f"The pick depends on how much FC counts: {cx(hi['config'])} wins while FC weighs more than "
                f"{100 * w:.1f} %, {cx(lo['config'])} below that. One geometric mean over all {nfc + nat} workloads "
                f"weighs FC {nfc}/{nfc + nat}: {cx(a['config'])} {perWl[a['config']]:.4f}, {cx(b['config'])} "
                f"{perWl[b['config']]:.4f}{', a tie' if abs(perWl[a['config']] / perWl[b['config']] - 1) < 0.01 else ''}"
                f". The distance d of the figure weighs attention more and picks "
                f"{cx(min(cross, key=lambda c: c['d'])['config'])}.")
    return f"""  <h2 id="h_geo">Across the families: one score per config</h2>
  <p class="lede">The score is the geometric mean of a config's two G<sub>ADP</sub> scores, √(FC G<sub>ADP</sub> × attention G<sub>ADP</sub>), so each family counts half; the ranking sorts by it, lower is better. {flip}</p>
  <div class="tablewrap"><table id="{tid}" class="ranks"><thead><tr><th>#</th><th>R × C</th><th>FC G<sub>ADP</sub></th><th>attention G<sub>ADP</sub></th><th>√(FC × attention)</th><th>rank by d</th><th>front</th></tr></thead><tbody>{body}</tbody></table></div>
"""


def compare_table(fam: str, la: dict, tid: str) -> str:
    """EDAP against ADP for one family (user, 2026-10-17: R x C, the ADP rank, the EDAP rank, nothing else), rows in
    ADP order."""
    ed = {c["config"]: c for c in json.loads((EDAP / f"ranking_{fam}.json").read_text())["configs"]}
    g = la["adp"][fam]["G_ADP"]
    if set(g) != set(ed):
        raise ValueError(f"{fam}: the EDAP and ADP results cover different configs")
    adp_order = sorted(g, key=lambda c: (g[c], c))
    body = "".join(f'<tr><td>{cx(c)}</td><td>{k + 1}</td><td>{ed[c]["rank"]}</td></tr>' for k, c in enumerate(adp_order))
    return (f'<div class="tablewrap"><table class="ranks" id="{tid}"><thead><tr><th>R × C</th><th>ADP rank</th>'
            f'<th>EDAP rank</th></tr></thead><tbody>{body}</tbody></table></div>')


def edap_vs_adp_section(la: dict) -> str:
    """The two rankings side by side per family (user, 2026-10-17)."""
    cards = [f'  <div class="family">\n    <h2>{title}</h2>\n    {compare_table(fam, la, tid)}\n  </div>'
             for fam, title, tid in (("fc", "FC", "t_cmp_fc"), ("attention", "Attention head", "t_cmp_att"))]
    cards_html = "\n".join(cards)
    return f"""<section aria-labelledby="h_cmp">
  <h2 id="h_cmp">EDAP against ADP, per family</h2>
  <p class="lede">Each config's rank by ADP and by EDAP (1 = best), rows in ADP order. EDAP is energy × ADP, so energy alone moves a config between the two.</p>
  <div class="families">
{cards_html}
  </div>
</section>
"""


CP_STAGES = (("gemm", "GEMM"), ("qk", "QKᵀ"), ("sm", "softmax"), ("pv", "PV"))   # the four stages (user, 2026-10-27)
CP_ORDER = [f"{r}x{c}" for r, c in sorted(CONFIGS, key=lambda rc: (rc[1], rc[0]))]   # by C, then R
PART_NAMES = dict(area_split=dict(dpe="the DPE tiles", clb="the CLBs", mem="the memory blocks"),
                  energy_split=dict(dpe="the DPE passes", clb="the CLB adds", traffic="the port traffic",
                                    mem="the memory bytes"))


def listed(xs: list) -> str:
    return xs[0] if len(xs) == 1 else f"{', '.join(xs[:-1])} and {xs[-1]}"


def absent_note(fam: dict, key: str) -> str:
    """The parts of a family's split that are 0 on some shapes (dse/stage1/breakdown.py `absent`), where, and their geometric
    mean where present; "" when every part is present everywhere."""
    parts = {}
    for c in CP_ORDER:
        s = fam[c][key]
        for k, m in s["absent"].items():
            parts.setdefault(k, []).append((c, m, s["shapes"], s["present"].get(k)))
    out = []
    for k, v in parts.items():
        if len(v) == len(CP_ORDER) and all(m == n for _, m, n, _ in v):
            out.append(f"{PART_NAMES[key][k]} are 0 on every shape")
            continue
        groups = {}
        for c, m, n, _ in v:
            groups.setdefault((m, n), []).append(cx(c))
        where = "; ".join(f"{m} of {n} shapes at {listed(cs)}" for (m, n), cs in groups.items())
        ps = [p for *_, p in v if p]
        out.append(f"{PART_NAMES[key][k]} are 0 on {where}"
                   + (f" ({span([100 * p for p in ps], '.0f')} % where present)" if ps else ""))
    return "; ".join(out)


def stage_leads(at: dict) -> str:
    """Per C, the stage with the largest share of the critical path and its range over that C's configs."""
    names = dict(CP_STAGES)
    byC = {C: [c for c in CP_ORDER if c.endswith(f"x{C}")] for C in sorted({int(c.split("x")[1]) for c in CP_ORDER})}
    out = []
    for C, cs in byC.items():
        leads = {max(at[c]["stages"], key=at[c]["stages"].get) for c in cs}
        if len(leads) == 1:
            k = leads.pop()
            out.append(f"at C = {C} {names[k]} leads ({span([100 * at[c]['stages'][k] for c in cs], '.0f')} % of the path)")
        else:
            out.append(f"at C = {C} " + ", ".join(f"{cx(c)} {names[max(at[c]['stages'], key=at[c]['stages'].get)]}"
                                                  for c in cs))
    return "; ".join(out)


def cp_summary() -> dict:
    return json.loads((RESULTS / "critical_path.json").read_text())["summary"]


def cp_table(at: dict, tid: str, xl: dict) -> str:
    """The attention configs' cycles, latency over the lowest config's, and the four stages' shares; a share that is
    0 because the stage is absent from some heads' paths is starred."""
    head = "".join(f"<th>{name}</th>" for _, name in CP_STAGES)
    body = "".join(f"<tr><td>{cx(c)}</td><td>{at[c]['T']:,.0f}</td><td>{xl[c]:.2f}</td>"
                   + "".join(f"<td>{100 * at[c]['stages'][k]:.0f} %{'*' if at[c]['stages_absent'].get(k) else ''}</td>"
                             for k, _ in CP_STAGES) + "</tr>" for c in CP_ORDER if c in at)
    return (f'<div class="tablewrap"><table id="{tid}" class="ranks"><thead><tr><th>R × C</th><th>cycles T</th>'
            f'<th>latency, × lowest</th>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def stage_absent(at: dict, nheads: int) -> str:
    """The stages absent from some heads' critical paths: where, how often, and their share where present."""
    names = dict(CP_STAGES)
    out = []
    for k, _ in CP_STAGES:
        where = [(c, at[c]["stages_absent"][k], at[c]["stages_present"].get(k)) for c in CP_ORDER
                 if at[c]["stages_absent"].get(k)]
        if not where:
            continue
        groups = {}
        for c, m, _ in where:
            groups.setdefault(m, []).append(cx(c))
        ps = [p for _, _, p in where if p]
        out.append(f"* {names[k]} is absent from the critical path of "
                   + "; ".join(f"{m} of {nheads} heads at {listed(cs)}" for m, cs in groups.items())
                   + " (the chain never waits on it there), so its geometric mean is 0 at those configs"
                   + (f"; where present it holds {span([100 * p for p in ps], '.0f')} % of the path" if ps else "")
                   + ".")
    return " ".join(out)


def critical_path_section() -> str:
    """The attention head's latency by stage (experiment.md §5 "breakdowns", §9.3), from dse/stage1/config_table.py's
    critical_path.json and the G_D ratios of dse/stage1/rank.py's latency_area.json."""
    cp = cp_summary()
    at, fc = cp["attention"], cp["fc"]
    la = json.loads((ADP / "latency_area.json").read_text())
    nheads = len(la["attention"]["workloads"])
    lo = min(c["G_D"] for c in la["attention"]["configs"])
    xl = {c["config"]: c["G_D"] / lo for c in la["attention"]["configs"]}
    names = dict(CP_STAGES)
    rng = lambda k: span([100 * at[c]["stages"][k] for c in CP_ORDER], ".0f")  # noqa: E731
    shares_txt = ", ".join(f"{names[k]} {rng(k)} %" for k, _ in CP_STAGES)
    return figure("cp", "Latency breakdown: the critical path by stage", "dse_critical_path.png",
                  "Stacked bars per crossbar config: the attention head's latency relative to the lowest config, split into the GEMM, QK^T, softmax and PV stages of its critical path",
                  f"Each build is run in the simulator, whose times carry their history: every decision keeps the input that bound it and every added latency is a labeled segment, so the head's done carries the one chain of waits that set it, from the start to the last output word, and the chain's cycles add up to the latency exactly. The chain is split into four stages: GEMM = the Q/K/V projections (with the controller's start), QKᵀ = the QK DIMM, softmax = the online softmax and its o-carry accumulator, PV = the PV DIMM. A bar's height is the config's latency over the lowest config's (the G<sub>D</sub> ratio, so the lowest bar is 1); its segments are the stages' shares of the path, the geometric mean over the {nheads} heads scaled to 100 %, written in % of the bar. Front configs in bold. FC has one stage, a GEMM pass of {span([fc[c]['T'] for c in CP_ORDER], '.0f')} cycles (config geometric means), so it has no bar here; its latency is the (a) panel above.") + f"""  <div class="families">
  <div class="family">
    <h2>Attention head: by stage</h2>
    {cp_table(at, "t_cp_att", xl)}
  </div>
  </div>
  <div class="notes">
    <p><b>Reading.</b> Over the {len(CP_ORDER)} configs the stages hold {shares_txt} of the head's latency. The leading stage: {stage_leads(at)}. {stage_absent(at, nheads)}</p>
    <p class="muted">A cycle that two inputs set together is charged to the first the model names (a tie). Where a stream feeds a crossbar directly (a GEMM's output into a DIMM converter) the chain records the crossbar's load, not the producer's words; the X bus's words are the projection crossbar's load. Per build, with the chain by kind of wait and by module as well: <code>dse/results/stage1/critical_path.json</code>; the config tables: <code>dse/results/stage1/attn_config_table.md</code>.</p>
  </div>
</section>
"""


def analysis_section() -> str:
    """Why attention and FC differ (experiment.md §9), from dse/stage1/breakdown.py's breakdown.json."""
    bd = json.loads((RESULTS / "breakdown.json").read_text())
    cp = cp_summary()["attention"]
    pick = CP_ORDER                                   # every config
    rows = "".join(
        f'<tr><td>{cx(c)}</td><td>{bd["fc"][c]["crossbars"]:.0f}</td><td>{100 * bd["fc"][c]["area_split"]["dpe"]:.0f} %</td>'
        f'<td>{bd["fc"][c]["cycles"]:.0f}</td><td>{bd["fc"][c]["fmax_mhz"]:.0f}</td>'
        f'<td>{bd["attention"][c]["crossbars"]:.0f}</td><td>{100 * bd["attention"][c]["area_split"]["clb"]:.0f} %</td>'
        f'<td>{bd["attention"][c]["cycles"]:,.0f}</td><td>{bd["attention"][c]["fmax_mhz"]:.0f}</td></tr>' for c in pick)
    at, fcb = bd["attention"], bd["fc"]
    la = {f: {c["config"]: c for c in json.loads((ADP / "latency_area.json").read_text())[f]["configs"]}
          for f in ("fc", "attention")}
    small, large = CP_ORDER[0], CP_ORDER[-1]
    rc = lambda c: tuple(int(x) for x in c.split("x"))  # noqa: E731
    used = lambda c: area.blockAreaMwta(*rc(c)) / (math.prod(area.footprint(*rc(c))) * area.MWTA_PER_CELL)  # noqa: E731
    sparse = min(at, key=lambda c: at[c]["used_cells"])
    rise = [c for c in CP_ORDER if rc(c)[0] == 512 and la["fc"][c]["G_A"] > la["fc"][f"256x{rc(c)[1]}"]["G_A"]]
    rise_txt = ("" if not rise else
                " Not at every step: at C = " + " and ".join(str(rc(c)[1]) for c in rise)
                + ", R = 512 takes more area than R = 256 (G<sub>A</sub> "
                + " and ".join(f"{la['fc'][f'256x{rc(c)[1]}']['G_A']:.2f} → {la['fc'][c]['G_A']:.2f}" for c in rise)
                + "): its 519 input pins make the tile 9 cells tall, its local input crossbar adds "
                + " and ".join(f"{100 * area.localCrossbarUm2(512) / area.logicAreaUm2(512, rc(c)[1]):.0f} %" for c in rise)
                + " to the logic, and the area then needs just over a whole number of columns, so the last column is "
                + "mostly empty (" + " and ".join(f"{100 * used(c):.0f} %" for c in rise)
                + " of the tile used; the tile rule, experiment.md §5.1).")
    xb_by_d = {}
    for r in data.attentionRows():
        xb_by_d.setdefault(int(r["d"]), []).append(int(r["wc_vtr"]))
    xb_txt = ", ".join(f"{min(v)}" + (f"–{max(v)}" if max(v) > min(v) else "") + (" crossbars" if i == 0 else "")
                       + f" for d = {d}" for i, (d, v) in enumerate(sorted(xb_by_d.items())))
    fc_xb = [int(r["wc_vtr"]) for r in data.fcRows()]  # the FC builds' crossbar counts (VPR's)
    fcp = [fcb[c]["passes"] for c in CP_ORDER]
    clbAt =lambda C: st.mean(at[c]["clb_count"] for c in CP_ORDER if rc(c)[1] == C) / 1000  # noqa: E731
    rng = lambda fam, k, f=1: (min(fam[c][k] for c in fam) * f, max(fam[c][k] for c in fam) * f)  # noqa: E731
    share = lambda fam, k: tuple(100 * v for v in rng({c: fam[c]["area_split"] for c in fam}, k))  # noqa: E731
    paid = lambda c: at[c]["pass_price_pj"]           # noqa: E731  the mean price paid per pass on the attention builds
    kp = lambda c: f"{at[c]['passes'] / 1000:.0f}k"   # noqa: E731
    return f"""<section aria-labelledby="h_why">
  <h2 id="h_why">Why attention and FC differ</h2>
  <p class="lede">FC rewards large crossbars: a larger array holds more weights per tile, so a layer needs fewer tiles, less area and less energy; with the one-pass bit-plane GEMM it also needs a shallower adder tree, and Fmax rises. Attention's crossbar count is set by the mapping, not by the array size, and each crossbar works on an I × I window (I = min(R, C)): a wider window (larger C) shortens the head but about doubles its soft logic, and a taller array (larger R at the same C) adds tile area and energy per pass but no work.</p>
  <div class="tablewrap"><table id="t_why"><thead><tr><th>R × C</th><th>FC crossbars</th><th>FC tile area</th><th>FC cycles</th><th>FC MHz</th><th>attention crossbars</th><th>attention CLB area</th><th>attention cycles</th><th>attention MHz</th></tr></thead><tbody>{rows}</tbody></table></div>
  <p class="legend muted">Crossbars, cycles and MHz: means over each family's workloads. Area shares from the VPR counts, summarized as in the figures above: the geometric mean of each part's share over the family's shapes, scaled to 100 %.</p>
  <div class="notes">
    <p><b>Architecture.</b> FC is a weight-stationary GEMV: the crossbars store the weights, {min(fc_xb)} to {max(fc_xb)} tiles per build. Attention multiplies activations by activations, so its crossbars act as EXP and LOG converters with identity weights on one I-wide window per pass. Their number follows the head dimension ({xb_txt}) and hardly changes with the array size; at {cx(sparse)} only {100 * at[sparse]['used_cells']:.1f} % of a converter's cells are in use.</p>
    <p><b>Area.</b> FC area is crossbar tiles ({share(fcb, 'dpe')[0]:.0f}–{share(fcb, 'dpe')[1]:.0f} %), and a larger tile stores a weight in less area ({fcb[large]['tile_cells'] / fcb[small]['tile_cells']:.0f}× the grid area for {math.prod(rc(large)) / math.prod(rc(small)):.0f}× the cells), so FC area is G<sub>A</sub> {la['fc'][small]['G_A']:.2f} at {cx(small)} and {la['fc'][large]['G_A']:.2f} at {cx(large)}.{rise_txt} Attention area is soft logic ({share(at, 'clb')[0]:.0f}–{share(at, 'clb')[1]:.0f} % CLB: about {clbAt(64):.1f}k CLBs at C = 64, {clbAt(128):.1f}k at 128, {clbAt(256):.1f}k at 256), plus crossbar tiles ({share(at, 'dpe')[0]:.0f}–{share(at, 'dpe')[1]:.0f} %) that grow with the array.</p>
    <p><b>Latency.</b> FC is one pass per tile, {rng(fcb, 'cycles')[0]:.0f}–{rng(fcb, 'cycles')[1]:.0f} cycles at {rng(fcb, 'fmax_mhz')[0]:.0f}–{rng(fcb, 'fmax_mhz')[1]:.0f} MHz. Attention takes {rng(at, 'cycles', 1e-3)[0]:.0f}k–{rng(at, 'cycles', 1e-3)[1]:.0f}k cycles at {rng(at, 'fmax_mhz')[0]:.0f}–{rng(at, 'fmax_mhz')[1]:.0f} MHz. Its projections stream every token through one GEMM copy, one crossbar pass per token and a pass every 10 cycles (8 bit planes in, 8 out), so their span follows n; the rest of the path is the score and probability streams between the modules, 8 planes per window, and the softmax's own passes. Where the cycles go, by stage, is the critical-path section below: {stage_leads(cp)}.</p>
    <p><b>Energy.</b> A crossbar pass fires the whole array (the cells, the ACAM on every column, the output buffer) and reads only the rows in use, so an attention pass costs {paid(small):.1f} pJ at {cx(small)} and {paid(large):.1f} pJ at {cx(large)} on average (the full array would be {at[small]['pass_price_full_pj']:.1f} and {at[large]['pass_price_full_pj']:.1f}). FC needs fewer passes as the array grows ({max(fcp):.0f} to {min(fcp):.0f} on average over its shapes), so its energy falls with size. Attention's pass count depends on I only (about {kp('128x64')}, {kp('128x128')}, {kp('256x256')} at I = 64, 128, 256), and the price still grows with R through the cells and the ACAM, so at a fixed I its energy rises with R.</p>
    <p><b>Assumptions behind it.</b> The fixed attention mapping (the crossbar count does not follow the array size), the pass price (the whole array fires; only the rows in use are read), one projection copy, the bit-plane port in the cycles (R bits in and C out per cycle, 8 planes per window, a pass every 10 cycles) with the row-parallel tile in the area, and FC as a single GEMV. Changing any of them could move the attention ranking.</p>
  </div>
</section>
"""


def main() -> int:
    la = json.loads((ADP / "latency_area.json").read_text())
    bd = json.loads((RESULTS / "breakdown.json").read_text())
    nfc, nat = len(la["fc"]["workloads"]), len(la["attention"]["workloads"])
    k = counts()
    page = f"""<title>NL-DPE Crossbar DSE</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>{CSS}</style>
<div class="wrap">
<header>
  <p class="eyebrow">v3 DSE · bit-plane RTL · VTR seeds 11, 13, 17 · the sweep of 2026-10-23 · crossbar tiles 2026-10-22</p>
  <h1>NL-DPE Crossbar DSE</h1>
  <p class="lede">Which crossbar size, rows R × columns C, gives the lowest latency and area? Attention: {k['nAt']} builds of one head ({k['nShapes']} shapes × {k['nCfg']} configs), each placed and routed with three VTR seeds. FC: {k['nFc']} GEMV builds ({k['nFcShapes']} shapes × {k['nCfg']} configs), synthesized in the same sweep. {TILES} One notation throughout: on each workload, a config's value is divided by the worst config's value, so the worst config scores 1 and lower is better; G is the geometric mean of those scores over a family's workloads, G<sub>A</sub> for area, G<sub>D</sub> for latency, G<sub>E</sub> for energy and G<sub>ADP</sub> for area × latency. Per family the plot is G<sub>A</sub> against G<sub>D</sub>; across the families, each config's G<sub>ADP</sub> in FC is x and in attention y. The Pareto front is the set of configs that no other config beats on both axes. G<sub>E</sub> is shown beside the fronts and is not part of them.</p>
</header>

{tile_section()}
{edap_vs_adp_section(la)}
{la_section("fc", "FC", "dse_la_fc.png",
            f"FC: G_D against G_A for {k['nCfg']} crossbar configs with the Pareto front, then each config's area split and energy split as stacked bars",
            f"{nfc} workloads, M × K × N: 1 × 512 × 128, 1 × 2048 × 256, 1 × 256 × 512, 1 × 512 × 512. (a) {front_caption(la['fc']['configs'])} (b) Each config's area as its G<sub>A</sub> over the lowest config's (the lowest bar is 1), split into DPE tiles, CLBs and memory blocks (the VPR counts). (c) Its energy the same way (G<sub>E</sub>), split into the DPE passes, the CLB adds, the passes' block-RAM port traffic and the memory bytes (the simulator's ledger). The shares are the geometric mean of each part's share over the {nfc} shapes, scaled to 100 %, written in % of the bar. A part that is 0 on a shape has a geometric mean of 0: {absent_note(bd['fc'], 'area_split')}; {absent_note(bd['fc'], 'energy_split')}. {bold_caption(la['fc']['configs'])}",
            la["fc"]["configs"], resource_table(bd["fc"], "t_fc_res", nfc) + fc_reading())}
{la_section("att", "Attention head", "dse_la_attention.png",
            f"Attention: G_D against G_A for {k['nCfg']} crossbar configs with the Pareto front, then each config's area split and energy split as stacked bars",
            f"{nat} workloads (n, d<sub>model</sub>, d): ViT-B/16 (256, 768, 64), DeiT-T (256, 192, 64), BERT-base (128, 768, 64), BERT-Tiny (128, 128, 64), JetFormer-150P (32, 64, 32), JetFormer-JetClass (128, 128, 16). (a) {front_caption(la['attention']['configs'])} (b) Each config's area as its G<sub>A</sub> over the lowest config's (the lowest bar is 1), split into DPE tiles, CLBs and memory blocks (the VPR counts). (c) Its energy the same way (G<sub>E</sub>), split into the DPE passes, the CLB adds and compares, the passes' block-RAM port traffic and the memory bytes (the simulator's ledger). The shares are the geometric mean of each part's share over the {nat} shapes, scaled to 100 %, written in % of the bar{(': ' + absent_note(bd['attention'], 'area_split') + '; ' + absent_note(bd['attention'], 'energy_split')) if absent_note(bd['attention'], 'area_split') or absent_note(bd['attention'], 'energy_split') else ''}. {bold_caption(la['attention']['configs'])}",
            la["attention"]["configs"], resource_table(bd["attention"], "t_att_res", nat) + att_reading())}
{analysis_section()}
{critical_path_section()}
{figure("cross", "Across the families: area-delay product", "dse_adp_cross.png",
        f"Attention G_ADP against the FC G_ADP for {k['nCfg']} crossbar configs, with the Pareto front",
        f"x = G<sub>ADP</sub> in FC, y = G<sub>ADP</sub> in attention; each is area × latency ÷ the largest on each workload, geometric mean over the family's workloads. Pareto front, from the best in FC to the best in attention: {front_text(la['adp']['cross']['configs'], 'G_FC')}. The circles mark equal distance d from the origin; the table is sorted by d. {cx(la['adp']['cross']['configs'][0]['config'])} (d = {la['adp']['cross']['configs'][0]['d']:.3f}) and {cx(la['adp']['cross']['configs'][1]['config'])} (d = {la['adp']['cross']['configs'][1]['d']:.3f}) are {100 * (la['adp']['cross']['configs'][1]['d'] / la['adp']['cross']['configs'][0]['d'] - 1):.2f} % apart: a tie.")}  {adp_table(la["adp"]["cross"]["configs"])}
{geo_table(la["adp"]["cross"]["configs"], nfc, nat)}</section>
<div class="notes muted">
  <p>Latency = cycles ÷ Fmax. {seed_note()} Area counts CLBs, crossbar tiles and memory blocks from VPR. {memory_note(k)}</p>
  <p>The three panels side by side (for a paper): <code>dse/results/stage1/adp/dse_la.pdf</code>. Scores: <code>dse/results/stage1/adp/latency_area.json</code>. The earlier EDAP rankings stay in <code>dse/results/stage1/edap/ranking_*.json</code>.</p>
</div>
</div>
<script>{SCRIPT}</script>
"""
    out = ADP / "dse_results.html"
    out.write_text(page)
    print(f"wrote {out} ({len(page)} bytes)")
    return 0


def main_edap() -> int:
    """The earlier EDAP page (superseded 2026-10-16 by the latency vs area page, main)."""
    fc = json.loads((EDAP / "ranking_fc.json").read_text())
    at = json.loads((EDAP / "ranking_attention.json").read_text())
    cr = json.loads((EDAP / "ranking_cross.json").read_text())
    a1, f1, c1 = at["configs"][0], fc["configs"][0], cr["configs"][0]
    c2 = cr["configs"][1]
    front = ", ".join(cx(c["config"]) for c in sorted((c for c in cr["configs"] if c["front"]), key=lambda c: c["G_FC"]))
    best_all = all(v == a1["config"] for v in at["best_per_workload"].values())
    k = counts()

    def pareto(cs: list) -> list:                      # the configs no other beats on both G_D and G_E x G_A
        pts = [(c["G_D"], c["G_E"] * c["G_A"], c["config"]) for c in cs]
        keep = [p for p in pts if not any(q[0] <= p[0] and q[1] <= p[1] and q != p for q in pts)]
        return [p[2] for p in sorted(keep)]
    fr_at, fr_fc = pareto(at["configs"]), pareto(fc["configs"])
    par_txt = (f"Attention: {cx(a1['config'])} beats every other config on both axes." if fr_at == [a1["config"]] else
               f"Attention: {cx(a1['config'])} has the lowest EDAP; its front, the configs no other beats on both axes, "
               f"is {', '.join(cx(c) for c in fr_at)}.")
    par_txt += (f" FC: {cx(f1['config'])} beats every other config on both axes." if fr_fc == [f1["config"]] else
                f" FC: {cx(f1['config'])} has the lowest EDAP; its front is {', '.join(cx(c) for c in fr_fc)}.")
    page = f"""<title>NL-DPE DSE EDAP View</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>{CSS}</style>
<div class="wrap">
<header>
  <p class="eyebrow">v3 DSE · bit-plane RTL · VTR seeds 11, 13, 17 · the sweep of 2026-10-23 · crossbar tiles 2026-10-22</p>
  <h1>NL-DPE Crossbar DSE, the EDAP view</h1>
  <p class="lede">Which crossbar size, rows R × columns C, gives the lowest EDAP (energy × latency × area)? Attention: {k['nAt']} builds of one head ({k['nShapes']} shapes × {k['nCfg']} configs), each placed and routed with three VTR seeds. FC: {k['nFc']} GEMV builds ({k['nFcShapes']} shapes × {k['nCfg']} configs), synthesized in the same sweep. {TILES} The notation of the latency vs area page: on each workload, a config's score is its EDAP ÷ the worst config's EDAP, so the worst scores 1 and lower is better; G<sub>EDAP</sub> is the geometric mean of its scores, and G<sub>E</sub>, G<sub>D</sub>, G<sub>A</sub> the same for energy, latency and area. {seed_lede()}</p>
</header>

<div class="families">
  <div class="family">
    <h2>Attention head</h2>
    <div class="winner"><span class="cfg">{cx(a1["config"])}</span><span class="g">G<sub>EDAP</sub> {a1["G_EDAP"]:.3f}</span></div>
    <p class="muted">{"Best on all " + str(len(at["workloads"])) + " workloads. " if best_all else ""}Workloads (n, d<sub>model</sub>, d): ViT-B/16 (256, 768, 64), DeiT-T (256, 192, 64), BERT-base (128, 768, 64), BERT-Tiny (128, 128, 64), JetFormer-150P (32, 64, 32), JetFormer-JetClass (128, 128, 16).</p>
    {family_table(at, "t_att")}
  </div>
  <div class="family">
    <h2>FC</h2>
    <div class="winner"><span class="cfg">{cx(f1["config"])}</span><span class="g">G<sub>EDAP</sub> {f1["G_EDAP"]:.3f}</span></div>
    <p class="muted">The FC builds are synthesized in the same sweep (the bit-plane GEMM, one pass per build) on the row-parallel tiles. Workloads M × K × N: 1 × 512 × 128, 1 × 2048 × 256, 1 × 256 × 512, 1 × 512 × 512.</p>
    {family_table(fc, "t_fc")}
  </div>
</div>
<p class="legend muted">G<sub>E</sub>, G<sub>D</sub>, G<sub>A</sub>: energy, latency and area, each ÷ the worst on the workload, geometric mean over the workloads (1.00 = the worst, lower is better).</p>

{figure("cross", "EDAP across the families", "dse_cross.png",
        f"G_EDAP in FC on x, G_EDAP in attention on y, one dot per crossbar config; closer to the origin is better and {cx(c1['config'])} is the closest",
        f"x = G<sub>EDAP</sub> in FC, y = G<sub>EDAP</sub> in attention, one dot per crossbar config; the closer a point is to the origin, the better, and d is that distance. Closest: {cx(c1['config'])}, d = {c1['d']:.3f}; next {cx(c2['config'])}, d = {c2['d']:.3f}. Pareto front: {front}.")}  {cross_table(cr)}
</section>

{figure("att", "Attention head ranking", "dse_attention.png",
        f"Attention head ranking: G_EDAP map over R and C, per-workload scores, G_EDAP per config, and G_E, G_D, G_A for {k['nCfg']} crossbar configs",
        "(a) G<sub>EDAP</sub> on the R × C grid. (b) Each workload's EDAP score, configs in rank order. (c) G<sub>EDAP</sub> per config. (d) G<sub>E</sub>, G<sub>D</sub> and G<sub>A</sub>.")}</section>

{figure("fc", "FC ranking", "dse_fc.png",
        f"FC ranking: G_EDAP map over R and C, per-workload scores, G_EDAP per config, and G_E, G_D, G_A for {k['nCfg']} crossbar configs",
        "The same four panels for the FC family.")}</section>

{figure("par", "Pareto fronts per family", "dse_pareto.png",
        "Pareto fronts: G_D against G_E times G_A, for FC and the attention head",
        f"x = G<sub>D</sub>, y = G<sub>E</sub> × G<sub>A</sub> (each value ÷ the worst on the workload, geometric means over the workloads). The diagonal lines are equal-EDAP lines, so their order is the ranking. {par_txt}")}</section>

<div class="notes muted">
  <p>{memory_note(k)}</p>
  <p>{seed_note()} Over the {k['nAt']} attention builds Fmax is {k['fmaxLo']:.0f}–{k['fmaxHi']:.0f} MHz. Latency = cycles ÷ Fmax; area counts CLBs, crossbar tiles and memory blocks from VPR.</p>
  <p>Data: <code>dse/results/stage1/new/attn_priced_results_new.csv</code>, <code>dse/results/stage1/new/fc_priced_results_new.csv</code>, <code>dse/results/stage1/edap/ranking_fc.json</code>, <code>dse/results/stage1/edap/ranking_attention.json</code>, <code>dse/results/stage1/edap/ranking_cross.json</code>.</p>
</div>
</div>
<script>{SCRIPT}</script>
"""
    out = EDAP / "dse_results_edap.html"
    out.write_text(page)
    print(f"wrote {out} ({len(page)} bytes)")
    return 0


def _self_test() -> int:
    """span and narrow_leads on adversarial inputs: no value, one value, two ends that print alike, an unsorted and a
    negative range; window widths ordered, overlapping, tied at a boundary, a single width, a wider window best."""
    fails = []

    def want(name: str, got, exp) -> None:
        if got != exp:
            fails.append(f"{name}: {got!r}, expected {exp!r}")
    try:
        fails.append(f"span of no value: {span([], '.1f')!r}, expected a ValueError")
    except ValueError:
        pass
    want("span of one value", span([5.0], ".1f"), "5.0")
    want("span, the ends print alike", span([0.3321, 0.3324], ".3f"), "0.332")
    want("span, unsorted", span([113.4, 103.2, 108.8], ".0f"), "103–113")
    want("span, negative", span([-16.2, 0.4], ".0f"), "-16–0")
    g = {"128x64": 0.33, "512x64": 0.36, "256x128": 0.48, "512x256": 0.92}
    by = {64: ["128x64", "512x64"], 128: ["256x128"], 256: ["512x256"]}
    want("narrow_leads, ordered", narrow_leads(g, by), True)
    want("narrow_leads, overlapping", narrow_leads({**g, "512x64": 0.50}, by), False)
    want("narrow_leads, tied at a boundary", narrow_leads({**g, "512x64": 0.48}, by), False)
    want("narrow_leads, a single width", narrow_leads({"128x64": 0.3}, {64: ["128x64"]}), False)
    want("narrow_leads, a wider window best", narrow_leads({**g, "512x256": 0.1}, by), False)
    for R, C in CONFIGS:                               # the tile steps on every config
        s = tile_steps(R, C)
        want(f"tile {R}x{C}: H from the pins", s["h"], math.ceil(max(R + 7, C + 5) / 60))
        want(f"tile {R}x{C}: the last step is the DSE's tile", (s["w"], s["h"]), area.footprint(R, C))
        want(f"tile {R}x{C}: no step shrinks", s["wLogic"] <= s["w"] and s["logic"] < s["block"] <= s["w"] * s["h"],
             True)
        want(f"tile {R}x{C}: W is the fewest whole columns", (s["w"] - 1) * s["h"] < s["block"], True)
        want(f"tile {R}x{C}: the block's growth is the crossbar's share",
             abs(s["block"] / s["logic"] - 1 - s["xbarPct"] / 100) < 1e-12, True)
    s = tile_steps(512, 64)
    want("tile 512x64: the local crossbar adds a column", (s["h"], s["wLogic"], s["w"]), (9, 1, 2))
    want("tile 512x64: the final tile over the logic", round(s["finalPct"]), 147)
    s = tile_steps(64, 64)
    want("tile 64x64: the local crossbar fits the slack", (s["h"], s["wLogic"], s["w"]), (2, 3, 3))
    for R in (32, 1024):                               # outside COFFE's sweep
        try:
            fails.append(f"tile {R}x64: {tile_steps(R, 64)!r}, expected a ValueError")
        except ValueError:
            pass
    want("tile section: one row per config", tile_section().count("<tr><td>"), len(CONFIGS))
    xs = [dict(config="c", G_FC=0.4, G_ATT=0.6, d=0.72, front=False), dict(config="a", G_FC=0.1, G_ATT=0.5, d=0.51,
          front=True), dict(config="b", G_FC=0.2, G_ATT=0.3, d=0.36, front=True)]
    got = geo_rows(xs)
    want("geo: order by g, not by d", [r["config"] for r in got], ["a", "b", "c"])
    want("geo: g of a", round(got[0]["g"], 12), round(math.sqrt(0.1 * 0.5), 12))
    scaled = geo_rows([{**x, "G_FC": 7 * x["G_FC"], "G_ATT": x["G_ATT"] / 3} for x in xs])
    want("geo: no normalizer moves the order", [r["config"] for r in scaled], ["a", "b", "c"])
    want("geo: the first is on the front", got[0]["front"], True)
    tie = geo_rows([dict(config="z", G_FC=0.2, G_ATT=0.1, d=0, front=True),
                    dict(config="y", G_FC=0.1, G_ATT=0.2, d=0, front=True)])
    want("geo: a tie in g goes by name", [r["config"] for r in tie], ["y", "z"])
    try:
        fails.append(f"geo with no config: {geo_rows([])!r}, expected a ValueError")
    except ValueError:
        pass
    w = flip_weight(got[0], got[1])                    # a: better in FC, b: better in attention
    sc = lambda r, v: r["fc"] ** v * r["att"] ** (1 - v)
    want("flip: the weights tie there", abs(sc(got[0], w) / sc(got[1], w) - 1) < 1e-12, True)
    want("flip: FC's better wins above it", sc(got[0], w + 0.01) < sc(got[1], w + 0.01), True)
    want("flip: attention's better wins below it", sc(got[1], w - 0.01) < sc(got[0], w - 0.01), True)
    want("flip: symmetric in the pair", flip_weight(got[1], got[0]) == w, True)
    want("flip: none when one dominates", flip_weight(got[0], got[2]), None)
    want("flip: none on a tie in one family", flip_weight(got[0], {**got[1], "fc": got[0]["fc"]}), None)
    want("geo table: one row per config", geo_table(xs, 4, 6).count("<tr"), len(xs) + 1)
    want("geo table: no weight flips a dominating pair", "at any weight" in geo_table(
        [dict(config="p", G_FC=0.1, G_ATT=0.1, d=0.1, front=True),
         dict(config="q", G_FC=0.2, G_ATT=0.2, d=0.3, front=False)], 4, 6), True)
    print(f"results_page self-test: {'ALL PASS' if not fails else 'FAIL'}" + "".join(f"\n  {f}" for f in fails))
    return 0 if not fails else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        sys.exit(_self_test())
    main()
    main_edap()
