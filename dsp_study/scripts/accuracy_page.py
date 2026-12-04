#!/usr/bin/env python3
"""accuracy_page.py: the accuracy page of the attention head implementations (exp.md D44), results/accuracy.html.
It reads the records of `accuracy.py --heads ... --json` (the recorded heads of the real models, D45; one file for each
model and length, work/accuracy_real/<model>_n<n>.json) and gives, for each model, length, crossbar size and
implementation, the relative error against the float64 reference (mean, smallest and largest over the runs), and the
ratio of the largest to the smallest error of dpe, dsp-draft and hybrid-draft.
  python3 dsp_study/scripts/accuracy_page.py [--records 'work/accuracy_real/*.json'] [--out results/accuracy.html]"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
SIZES = ("128x64", "512x256")
IMPLS = ("dpe", "dsp-draft", "dsp-full", "hybrid-draft", "hybrid-full")
COMPARED = ("dpe", "dsp-draft", "hybrid-draft")
NO_CROSSBAR = ("dsp-draft", "dsp-full")
ADP_HEADS = {"DPE-based": "dpe", "DSP-only": "dsp-draft", "Hybrid": "hybrid-draft"}   # the draft heads of the ADP sweep
DM = {"bert-tiny": 128, "deit-t": 192, "bert-mini": 256, "deit-s": 384, "smollm-135m": 576, "bert-base": 768}
REF = "float64"                                 # the reference column of the precision table (D49)
STAGES = ("Projections (Q, K, V)", "QKᵀ", "Softmax", "PV", "Output projection")


def precision():
    """The bits of the input and the output of each stage (exp.md D49): {stage: [(input, output) for the reference, the
    floor (D46) and each of IMPLS]}. A value is bits, or {name: bits} where its parts differ. The full heads take their widths from
    dsp/full_precision/ref.py; the others are of the Python model of accuracy.py."""
    if str(STUDY) not in sys.path:
        sys.path.insert(0, str(STUDY))
    import accuracy as acc
    fp = acc.fp
    sb = {h: fp.score_bits(h) for h in fp.HEADS}
    qk = {h: fp.HEADS[h]["QB"] for h in fp.HEADS}
    pv = {"P": fp.PB, "V": fp.VB}
    cells = {  # dpe, dsp-draft, dsp-full, hybrid-draft, hybrid-full
        STAGES[0]: [(8, 8), (8, 8), (8, {"Q, K": qk["dsp"], "V": fp.VB}), (8, 8), (8, qk["hybrid"])],
        STAGES[1]: [(8, 8), (8, 8), (qk["dsp"], sb["dsp"]), (8, 8), (qk["hybrid"], sb["hybrid"])],
        STAGES[2]: [(8, {"log P": 8}), (8, 8), (sb["dsp"], fp.PB), (8, 8), (sb["hybrid"], fp.PB)],
        STAGES[3]: [(8, 8), (8, 8), (pv, fp.HEADS["dsp"]["OB"]), (8, 8), (pv, fp.HEADS["hybrid"]["OB"])],
        STAGES[4]: [(8, 8), (8, 8), (fp.HEADS["dsp"]["OB"], 8), (8, 8), (fp.HEADS["hybrid"]["OB"], 8)],
    }
    floor = [(8, REF), (REF, REF), (REF, REF), (REF, REF), (REF, 8)]      # D46: 8 bits in, float64 inside, 8 bits out
    return {s: [(REF, REF), f] + c for (s, c), f in zip(cells.items(), floor)}


def bits_html(v):
    """A value of the precision table: bits above 8 in bold; the parts of a value with their names."""
    one = lambda b: f"<b>{b}</b>" if isinstance(b, int) and b > 8 else str(b)  # noqa: E731
    return ", ".join(f"{one(b)} ({k})" for k, b in v.items()) if isinstance(v, dict) else one(v)


def precision_html(table):
    """The precision table: a row for each stage, a column for the reference and for each implementation."""
    out = ['<table class="prec"><thead><tr><th>Stage</th>' + "".join(f'<th class="num">{i}</th>' for i in (f"{REF} reference", "floor", *IMPLS))
           + "</tr></thead><tbody>"]
    out += [f"<tr><td>{s}</td>" + "".join(f'<td class="num">{bits_html(i)} → {bits_html(o)}</td>' for i, o in c) + "</tr>"
            for s, c in table.items()]
    return "\n".join(out + ["</tbody></table>"])


def load_adp(path):
    """The ADP (tiles x us) of the draft heads of the sweep: {(implementation, crossbar, d_model, n): ADP}; the DSP-only
    head has no crossbar ("")."""
    out = {}
    for r in csv.DictReader(open(path)):
        if r["status"] == "ok" and r["head"] in ADP_HEADS and r["adp_tiles_us"]:
            size = "" if r["dpe_size"] == "none" else r["dpe_size"]
            out[ADP_HEADS[r["head"]], size, int(r["d_model"]), int(r["n"])] = float(r["adp_tiles_us"])
    return out


def pareto(adp_a, err_a, adp_b, err_b):
    """A against B: "better" (A dominates B: not worse in ADP and in error, better in one), "worse" (B dominates A),
    "trade-off" (one is cheaper, the other is more accurate), or "same"."""
    if adp_a == adp_b and err_a == err_b:
        return "same"
    if adp_a <= adp_b and err_a <= err_b:
        return "better"
    if adp_a >= adp_b and err_a >= err_b:
        return "worse"
    return "trade-off"
NAMES = {"bert-tiny": "BERT-Tiny", "deit-t": "DeiT-T", "bert-mini": "BERT-Mini", "deit-s": "DeiT-S",
         "smollm-135m": "SmolLM-135M", "bert-base": "BERT-base", "random": "Random weights"}


def summarize(records, adp=None):
    """The models (name, d_model, lengths, native length: above it X joins several inputs; none if no record says it),
    in the order of d_model; and for each crossbar size the points (model, n), each with: the floor (mean, in %); the
    added error of each implementation (exp.md D46: sqrt(error^2 - floor^2) in each run; mean, smallest, largest, in
    %; the error itself where no floor is recorded), and its error (mean, "total"); the ratio of the largest to the
    smallest added error of dpe, dsp-draft and hybrid-draft and its log2 (the error precision bits; none if one is
    missing). With the ADP of the draft heads (load_adp): for dsp-draft and hybrid-draft, x = ADP / ADP of dpe,
    y = added error / added error of dpe, and the verdict against dpe (pareto), where both exist, and the ADP of dpe
    (adp_dpe; none without an ADP point) (exp.md D47)."""
    by = {}
    for r in records:
        by.setdefault((r["model"], r["n"], r["impl"], r["crossbar"]), {})[r["seed"]] = 100 * r["rel"]
    seeds = sorted({r["seed"] for r in records})
    shapes = sorted({(r["dm"], r["model"], r["n"]) for r in records})
    native = {}
    for r in records:
        if "native" in r:
            native[r["model"]] = max(native.get(r["model"], 0), r["native"])
    models = [dict(id=m, name=NAMES.get(m, m), dm=dm, ns=[n for d2, m2, n in shapes if m2 == m], native=native.get(m))
              for dm, m in sorted({(dm, m) for dm, m, _ in shapes})]
    out = {}
    for size in SIZES:
        points = []
        for dm, model, n in shapes:
            fl = by.get((model, n, "floor", ""), {})
            p = dict(model=model, dm=dm, n=n, err={}, floor=sum(fl.values()) / len(fl) if fl else None)
            for impl in IMPLS:
                cell = by.get((model, n, impl, "" if impl in NO_CROSSBAR else size))
                if cell:
                    v = [math.sqrt(max(e * e - fl[s] ** 2, 0)) if s in fl else e for s, e in cell.items()]
                    p["err"][impl] = dict(mean=sum(v) / len(v), lo=min(v), hi=max(v), total=sum(cell.values()) / len(cell))
            e = [p["err"][k]["mean"] for k in COMPARED if k in p["err"]]
            p["ratio"] = max(e) / min(e) if len(e) == len(COMPARED) and min(e) > 0 else None
            p["bits"] = math.log2(p["ratio"]) if p["ratio"] else None          # the error precision bits
            p["pareto"] = {}
            dm_ = DM.get(model, dm)
            ref = (adp or {}).get(("dpe", size, dm_, n))
            p["adp_dpe"] = ref
            for impl in COMPARED[1:]:
                a = (adp or {}).get((impl, "" if impl in NO_CROSSBAR else size, dm_, n))
                if ref and a and impl in p["err"] and p["err"].get("dpe", {}).get("mean", 0) > 0:
                    e, e0 = p["err"][impl]["mean"], p["err"]["dpe"]["mean"]
                    p["pareto"][impl] = dict(x=a / ref, y=e / e0, verdict=pareto(a, e, ref, e0))
            points.append(p)
        out[size] = points
    return dict(models=models, sizes=out, seeds=seeds)


def load(pattern):
    records = []
    for f in sorted(glob.glob(str(STUDY / pattern))):
        records += json.loads(Path(f).read_text())
    return records


def page(summary):
    return PAGE.replace("/*DATA*/null", json.dumps(summary, separators=(",", ":"))).replace(
        "<!--PRECISION-->", precision_html(precision()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--records", default="work/accuracy_real/*.json")
    ap.add_argument("--out", type=Path, default=STUDY / "results" / "accuracy.html")
    ap.add_argument("--adp", type=Path, default=STUDY / "results" / "attention_sweep.csv")
    a = ap.parse_args(argv)
    s = summarize(load(a.records), load_adp(a.adp))
    a.out.write_text(page(s))
    n = sum(len(p["err"]) for pts in s["sizes"].values() for p in pts)
    print(f"{a.out}: {len(s['models'])} models, {len(s['seeds'])} runs, {n} points")
    return 0


PAGE = r"""<title>Attention Head Accuracy</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>
/* Layout: one column; the figure as three small panels in a row; the comparison as one table. */
:root {
  --bg: #f6f7f9; --fg: #1b2028; --muted: #5d6673; --rule: #dce1e7; --grid: #e6e9ee; --panel: #ffffff;
  --c-dpe: #2a78d6; --c-dsp: #eb6834; --c-hyb: #1baf7a;
  --good: #0a7d1e; --good-bg: #e3f4e5; --bad: #b42d2e; --bad-bg: #fbe5e5; --same-bg: #eceef2;
  --sans: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #0f1318; --fg: #e3e7ec; --muted: #98a2ae; --rule: #252c35; --grid: #1f252d; --panel: #151a21;
  --c-dpe: #3987e5; --c-dsp: #d95926; --c-hyb: #199e70;
  --good: #53c556; --good-bg: #14301a; --bad: #eb6263; --bad-bg: #3a1a1b; --same-bg: #232a33; color-scheme: dark; } }
:root[data-theme="dark"] {
  --bg: #0f1318; --fg: #e3e7ec; --muted: #98a2ae; --rule: #252c35; --grid: #1f252d; --panel: #151a21;
  --c-dpe: #3987e5; --c-dsp: #d95926; --c-hyb: #199e70;
  --good: #53c556; --good-bg: #14301a; --bad: #eb6263; --bad-bg: #3a1a1b; --same-bg: #232a33; color-scheme: dark; }
body { background: var(--bg); color: var(--fg); font: 15px/1.55 var(--sans); }
main { max-width: 1080px; margin: 0 auto; padding-block: 28px 56px;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
h1 { font-size: 30px; font-weight: 600; margin: 0; text-wrap: balance; }
h2 { font-size: 20px; font-weight: 600; margin: 0; text-wrap: balance; }
p { margin: 0; max-width: 72ch; }
.muted { color: var(--muted); }
header { display: grid; gap: 12px; padding-block: 0 20px; }
section { display: grid; grid-template-columns: minmax(0, 1fr); gap: 12px; padding-block: 24px; border-top: 1px solid var(--rule); }
.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.controls span { color: var(--muted); margin-right: 4px; }
.controls button { font: 500 14px var(--sans); color: var(--fg); background: var(--panel); border: 1px solid var(--rule);
  border-radius: 6px; padding: 5px 12px; cursor: pointer; }
.controls button[aria-pressed="true"] { border-color: var(--fg); box-shadow: inset 0 0 0 1px var(--fg); }
.controls button:focus-visible, details summary:focus-visible, svg rect:focus-visible { outline: 2px solid var(--c-dpe); outline-offset: 2px; }
.key { display: inline-block; width: 26px; height: 0; border-top: 2.5px solid; flex: none; transform: translateY(-4px); }
.key.dash { border-top-style: dashed; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 14px; }
.legend span { display: inline-flex; gap: 8px; align-items: center; }
.panels { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }
@media (max-width: 760px) { .panels { grid-template-columns: minmax(0, 1fr); } }
figure { margin: 0; background: var(--panel); border: 1px solid var(--rule); border-radius: 8px; padding: 10px 10px 4px; min-width: 0; position: relative; }
figcaption { font-weight: 600; font-size: 14px; }
figure .sub { color: var(--muted); font-size: 12.5px; min-height: 1.55em; }
svg.chart { width: 100%; height: auto; display: block; overflow: visible; }
svg.chart text { fill: var(--muted); font: 11px var(--mono); }
svg.chart .grid { stroke: var(--grid); stroke-width: 1; }
svg.chart .axis { stroke: var(--rule); stroke-width: 1; }
svg.chart .ln { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
svg.chart .dash { stroke-dasharray: 6 4; }
svg.chart .dot { stroke: var(--panel); stroke-width: 2; }
h3 { font-size: 16px; font-weight: 600; margin: 6px 0 0; }
svg.chart .cross { stroke: var(--muted); stroke-width: 1; }
.tip { position: absolute; pointer-events: none; background: var(--panel); border: 1px solid var(--rule); border-radius: 6px;
  padding: 6px 9px; font-size: 12.5px; box-shadow: 0 4px 14px rgba(0,0,0,.12); min-width: 168px; z-index: 2; }
.tip .t { color: var(--muted); margin-bottom: 3px; }
.tip .r { display: flex; gap: 8px; align-items: baseline; }
.tip .r b { font-family: var(--mono); font-weight: 500; min-width: 52px; text-align: right; }
.tip .r span { color: var(--muted); }
.tip .key { width: 16px; transform: translateY(-3px); }
ul.rules { margin: 0; padding-left: 20px; display: grid; gap: 3px; max-width: 80ch; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; font-size: 14px; }
th, td { padding: 6px 12px; text-align: left; border-bottom: 1px solid var(--rule); white-space: nowrap; }
th { font-weight: 600; font-size: 13px; color: var(--muted); }
.num { text-align: right; font-family: var(--mono); font-size: 13.5px; font-variant-numeric: tabular-nums; }
tr.group td { padding-top: 14px; font-weight: 600; border-bottom: none; }
tr.note td { white-space: normal; color: var(--muted); font-size: 13px; padding-top: 8px; }
svg.chart .good { fill: var(--good-bg); }
svg.chart .bad { fill: var(--bad-bg); }
svg.chart .ref { stroke: var(--muted); stroke-width: 1; stroke-dasharray: 3 3; }
svg.chart text.corner { font: 10px var(--sans); fill: var(--muted); }
svg.chart text.tag { font: 10px var(--mono); fill: var(--fg); }
svg.chart .thin { fill: none; stroke-width: 1.5; opacity: 0.6; }
td .v { font-family: var(--mono); font-size: 13.5px; display: inline-block; min-width: 4.2em; text-align: right; margin-right: 8px; }
.chip { display: inline-block; border-radius: 999px; padding: 1px 9px; font-size: 12.5px; font-weight: 500; }
.chip.yes { color: var(--good); background: var(--good-bg); }
.chip.no { color: var(--bad); background: var(--bad-bg); }
.limit input { font: 500 14px var(--mono); width: 4.5em; padding: 3px 6px; color: var(--fg); background: var(--panel);
  border: 1px solid var(--rule); border-radius: 6px; }
details summary { cursor: pointer; font-weight: 600; }
table.prec th, table.prec td { padding: 4px 7px; }
table.prec th { font-family: var(--sans); }
table.prec td.num { font-family: var(--mono); font-size: 12px; }
table.prec td:first-child { font-weight: 600; }
ul.notes { font-size: 13.5px; color: var(--muted); }
details[open] summary { margin-bottom: 10px; }
</style>

<main>
<header>
  <h1>Attention Head Accuracy</h1>
  <p class="muted">Real weights and real inputs: head 0 of layer 0 of each model. <span id="nsets">8</span> runs for each
  shape (text windows or images). Values from the Python model of each implementation.</p>
</header>

<section aria-labelledby="h-prec">
  <h2 id="h-prec">Precision of each stage</h2>
  <p class="muted">Input bits → output bits of each stage. Bold: more than 8 bits. The weights have 8 bits.</p>
  <div class="scroll"><!--PRECISION--></div>
  <ul class="rules notes">
    <li>Softmax gives P. PV gives O = PV ÷ (row sum of P).</li>
    <li>dpe gives P to PV as its logarithm, log P.</li>
  </ul>
</section>

<section aria-labelledby="h-err">
  <h2 id="h-err">Added error against the float64 reference</h2>
  <p class="muted">Added error in %: the error above the floor of the 8-bit inputs (see the table). Lower is better.
  Mean of the runs. Each panel has its own vertical scale.</p>
  <div class="legend" id="legend"></div>
  <div id="groups"></div>
</section>

<section aria-labelledby="h-pareto">
  <h2 id="h-pareto">Cost against accuracy (Pareto)</h2>
  <ul class="rules">
    <li>ADP = area × delay. Lower is better. It comes from the builds of the draft heads.</li>
    <li>Select n with the buttons. Each panel shows the three designs at that n.</li>
    <li>x = ADP ÷ ADP of dpe. y = added error ÷ added error of dpe. Lower is better on both axes.</li>
    <li>Each design is divided by dpe at the same n. So dpe is always at (1, 1). The values of dpe are under the title
    of the panel.</li>
    <li>Green corner (lower left): cheaper and more accurate than dpe. The design dominates dpe. No error limit is needed.</li>
    <li>Red corner (upper right): more cost and more error. dpe dominates the design.</li>
    <li>Other two corners: a trade-off. One design is cheaper, the other is more accurate. Only the error that the task
    can accept can decide.</li>
    <li>DeiT has no points at n = 128 and 256: its shortest input is n = 197, and the ADP study has no build at
    n = 197.</li>
  </ul>
  <div class="controls" role="group" aria-label="Sequence length" id="npick"></div>
  <div class="legend" id="legend2"></div>
  <div id="pareto"></div>
</section>

<section aria-labelledby="h-same">
  <h2 id="h-same">Similar accuracy?</h2>
  <ul class="rules">
    <li>Error: how far the output of the head is from the float64 NumPy output, as a percentage of the size of that
    output. 0 % is the same output.</li>
    <li>Floor: the error of a head that reads 8-bit X and weights, writes an 8-bit Y, and has no rounding inside. Each
    design reads and writes 8 bits, so no design is better.</li>
    <li>Added error = √(error² − floor²): the error that a design adds above the floor. Each % in the table is an added
    error, mean of the <span class="k">8</span> runs (the floor column is the floor). Added error at most the floor:
    the design loses at most 0.5 bit.</li>
    <li>The head keeps each value in a fixed number of bits, mostly 8.</li>
    <li>A value between two levels goes to the nearest level. The rounding error is at most half a step.</li>
    <li>One more bit gives two times the levels. The step is half, so the rounding error is about half.</li>
    <li>So an error 2 times larger is like 1 bit less precision. 4 times larger is like 2 bits.</li>
    <li>Error precision bits = log2(largest ÷ smallest added error) of dpe, dsp-draft and hybrid-draft.</li>
    <li class="limit"><label for="limit">Similar accuracy if the error precision bits are at most</label>
    <input id="limit" type="number" min="0" max="5" step="0.1" value="1"> bit. Only then compare the ADP.</li>
  </ul>
  <div class="controls" role="group" aria-label="Crossbar size" id="szpick">
    <span>Crossbar size for dpe and hybrid-draft:</span>
    <button type="button" id="sz-128x64" data-size="128x64" aria-pressed="true">128 × 64</button>
    <button type="button" id="sz-512x256" data-size="512x256" aria-pressed="false">512 × 256</button>
  </div>
  <p id="sum"></p>
  <div class="scroll"><table id="cmp"></table></div>
</section>

<section aria-labelledby="h-tab">
  <details>
    <summary id="h-tab">All values</summary>
    <div class="scroll"><table id="all"></table></div>
  </details>
</section>
</main>

<script>
const DATA = /*DATA*/null;
const IMPLS = [
  {id: "dpe", c: "--c-dpe", dash: false}, {id: "dsp-draft", c: "--c-dsp", dash: false},
  {id: "dsp-full", c: "--c-dsp", dash: true}, {id: "hybrid-draft", c: "--c-hyb", dash: false},
  {id: "hybrid-full", c: "--c-hyb", dash: true}];
const label = i => i.name || i.id;
const COMPARED = ["dpe", "dsp-draft", "hybrid-draft"];
const SHOWN = [...COMPARED, "dsp-full", "hybrid-full"];                 // the columns of the table
const MODELS = DATA.models;
const SVG = "http://www.w3.org/2000/svg";
const PCT = " %";
let size = "128x64";
try { const s = localStorage.getItem("acc-size"); if (s && DATA.sizes[s]) size = s; } catch (e) {}

function el(tag, attrs, text, svg) {
  const e = svg ? document.createElementNS(SVG, tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}
const fmt = v => v >= 10 ? v.toFixed(1) : v.toFixed(2);
const pts = (s = size) => DATA.sizes[s];
const point = (m, n, s = size) => pts(s).find(p => p.model === m.id && p.n === n);
const SIZE_NAME = s => s.replace("x", " × ");
const key = i => el("i", {class: "key" + (i.dash ? " dash" : ""), style: `color: var(${i.c})`});

function niceMax(v) {
  for (const m of [5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100]) if (v <= m) return m;
  return Math.ceil(v / 50) * 50;
}

function legend() {
  document.getElementById("legend").replaceChildren(...IMPLS.map(i => {
    const s = el("span");
    s.append(key(i), document.createTextNode(label(i)));
    return s;
  }));
}

function groups() {
  const box = document.getElementById("groups");
  box.replaceChildren();
  for (const s of Object.keys(DATA.sizes)) {
    const h = el("h3", {}, `Crossbar ${SIZE_NAME(s)} (dpe and hybrid)`), grid = el("div", {class: "panels"});
    panels(grid, s);
    box.append(h, grid);
  }
}

function panels(box, s) {
  const W = 320, H = 236, L = 40, R = 10, T = 10, B = 34;
  const point_ = (m, n) => point(m, n, s);
  for (const m of MODELS) {
    const NS = m.ns, lo = Math.log2(NS[0]), hi = Math.log2(NS[NS.length - 1]);
    let top = 0;
    for (const n of NS) { const q = point_(m, n); if (q) for (const id of Object.keys(q.err)) top = Math.max(top, q.err[id].mean); }
    const ymax = niceMax(top), step = ymax <= 20 ? 5 : ymax <= 50 ? 10 : 20;
    const y = v => T + (1 - v / ymax) * (H - T - B);
    const x = n => NS.length === 1 ? (L + W - R) / 2 : L + (Math.log2(n) - lo) / (hi - lo) * (W - L - R);
    const fig = el("figure");
    fig.append(el("figcaption", {}, `${m.name}, d_model = ${m.dm}`));
    const svg = el("svg", {class: "chart", viewBox: `0 0 ${W} ${H}`, role: "img",
      "aria-label": `Relative error against n for ${m.name}`}, undefined, true);
    for (let v = 0; v <= ymax + 1e-9; v += step) {
      svg.append(el("line", {class: v ? "grid" : "axis", x1: L, x2: W - R, y1: y(v), y2: y(v)}, undefined, true));
      svg.append(el("text", {x: L - 6, y: y(v) + 3.5, "text-anchor": "end"}, `${v}${PCT}`, true));
    }
    for (const n of NS) svg.append(el("text", {x: x(n), y: H - B + 15, "text-anchor": "middle"}, String(n), true));
    svg.append(el("text", {x: (L + W - R) / 2, y: H - 3, "text-anchor": "middle"}, "n (sequence length)", true));
    for (const i of IMPLS) {
      const xy = NS.map(n => { const q = point_(m, n); return q && q.err[i.id] ? [x(n), y(q.err[i.id].mean)] : null; });
      let d = "", pen = false;
      for (const c of xy) { if (!c) { pen = false; continue; } d += (pen ? "L" : "M") + c[0].toFixed(1) + "," + c[1].toFixed(1); pen = true; }
      svg.append(el("path", {class: "ln" + (i.dash ? " dash" : ""), d, style: `stroke: var(${i.c})`}, undefined, true));
      for (const c of xy) if (c) svg.append(el("circle", {class: "dot", cx: c[0], cy: c[1], r: 4, style: `fill: var(${i.c})`}, undefined, true));
    }
    const cross = el("line", {class: "cross", y1: T, y2: H - B, visibility: "hidden"}, undefined, true);
    svg.append(cross);
    const hit = el("rect", {x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent", tabindex: "0",
      "aria-label": `Values for ${m.name}; use the arrow keys`}, undefined, true);
    svg.append(hit);
    fig.append(svg);
    const tip = el("div", {class: "tip", hidden: ""});
    fig.append(tip);
    let k = NS.length - 1;
    const show = idx => {
      k = Math.max(0, Math.min(NS.length - 1, idx));
      const n = NS[k], q = point_(m, n);
      cross.setAttribute("x1", x(n)); cross.setAttribute("x2", x(n)); cross.setAttribute("visibility", "visible");
      tip.replaceChildren(el("div", {class: "t"}, `${m.name}, n = ${n}, crossbar ${SIZE_NAME(s)}`));
      for (const i of IMPLS) {
        if (!q || !q.err[i.id]) continue;
        const e = q.err[i.id], r = el("div", {class: "r"});
        r.append(key(i), el("b", {}, `${fmt(e.mean)}${PCT}`), el("span", {}, `${label(i)} (runs: ${fmt(e.lo)} to ${fmt(e.hi)})`));
        tip.append(r);
      }
      tip.hidden = false;
      const b = svg.getBoundingClientRect(), fx = (x(n) / W) * b.width;
      tip.style.left = Math.min(Math.max(fx - 80, 4), fig.clientWidth - tip.offsetWidth - 4) + "px";
      tip.style.top = (b.height * 0.08) + "px";
    };
    const hide = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); };
    hit.addEventListener("pointermove", ev => {
      const b = svg.getBoundingClientRect(), px = (ev.clientX - b.left) / b.width * W;
      let best = 0;
      NS.forEach((n, j) => { if (Math.abs(x(n) - px) < Math.abs(x(NS[best]) - px)) best = j; });
      show(best);
    });
    hit.addEventListener("pointerleave", hide);
    hit.addEventListener("focus", () => show(k));
    hit.addEventListener("blur", hide);
    hit.addEventListener("keydown", ev => {
      if (ev.key === "ArrowRight") { show(k + 1); ev.preventDefault(); }
      if (ev.key === "ArrowLeft") { show(k - 1); ev.preventDefault(); }
    });
    box.append(fig);
  }
}

const PARETO = [{id: "dsp-draft", c: "--c-dsp"}, {id: "hybrid-draft", c: "--c-hyb"}];
const DESIGNS = [{id: "dpe", c: "--c-dpe"}, ...PARETO];
const WORD = {better: "dominates dpe", worse: "dpe dominates it", "trade-off": "a trade-off with dpe", same: "the same as dpe"};
// the lengths with an ADP point; the first selected n is 512, which each model has
const NSET = [...new Set(Object.values(DATA.sizes).flat().filter(p => Object.keys(p.pareto || {}).length).map(p => p.n))].sort((a, b) => a - b);
let nSel = NSET.includes(512) ? 512 : NSET[0];
try { const v = parseInt(localStorage.getItem("acc-n"), 10); if (NSET.includes(v)) nSel = v; } catch (e) {}

function sci(v) {
  // 8.8 × 10⁶: two digits and a power of ten
  const k = Math.floor(Math.log10(v)), sup = String(k).split("").map(c => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]).join("");
  return `${(v / 10 ** k).toFixed(1)} × 10${sup}`;
}

function mark(id, cx, cy) {
  // the shape of each design, so that the design is not shown by its color only: dpe a circle, dsp-draft a square,
  // hybrid-draft a diamond
  const c = DESIGNS.find(i => i.id === id).c, style = `fill: var(${c})`;
  if (id === "dsp-draft") return el("rect", {class: "dot", x: cx - 4.5, y: cy - 4.5, width: 9, height: 9, rx: 1.5, style}, undefined, true);
  if (id === "hybrid-draft") return el("path", {class: "dot", d: `M${cx},${cy - 6}L${cx + 6},${cy}L${cx},${cy + 6}L${cx - 6},${cy}Z`, style}, undefined, true);
  return el("circle", {class: "dot", cx, cy, r: 5, style}, undefined, true);
}

function counts(s, n, unit) {
  // the verdicts against dpe at the crossbar s, at the length n (all lengths if n is null)
  const count = {};
  for (const p of pts(s)) if (n === null || p.n === n) for (const [id, c] of Object.entries(p.pareto || {})) {
    count[id] = count[id] || {}; count[id][c.verdict] = (count[id][c.verdict] || 0) + 1;
  }
  return PARETO.filter(i => count[i.id]).map(i => {
    const c = count[i.id], all = Object.values(c).reduce((a, b) => a + b, 0);
    return `${i.id} dominates dpe at ${c.better || 0} of ${all} ${unit}` + (c["trade-off"] ? `, trade-off at ${c["trade-off"]}` : "") +
      (c.worse ? `, dpe dominates it at ${c.worse}` : "");
  }).join("; ");
}

function nPick() {
  const box = document.getElementById("npick");
  box.replaceChildren(el("span", {}, "Sequence length n:"), ...NSET.map(n => {
    const b = el("button", {type: "button", "aria-pressed": String(n === nSel)}, String(n));
    b.addEventListener("click", () => {
      nSel = n;
      try { localStorage.setItem("acc-n", String(n)); } catch (e) {}
      nPick(); paretoGroups();
    });
    return b;
  }));
}

function paretoGroups() {
  const box = document.getElementById("pareto");
  box.replaceChildren();
  document.getElementById("legend2").replaceChildren(...DESIGNS.map(i => {
    const s = el("span"), k = el("svg", {width: 14, height: 14, viewBox: "-7 -7 14 14", "aria-hidden": "true"}, undefined, true);
    k.append(mark(i.id, 0, 0));
    s.append(k, document.createTextNode(i.id));
    return s;
  }));
  for (const s of Object.keys(DATA.sizes)) {
    const grid = el("div", {class: "panels"});
    for (const m of MODELS) grid.append(paretoPanel(m, s, nSel));
    box.append(el("h3", {}, `Crossbar ${SIZE_NAME(s)} (dpe and hybrid-draft)`),
      el("p", {class: "muted"}, `At n = ${nSel}: ${counts(s, nSel, "models")}.`),
      el("p", {class: "muted"}, `At all n: ${counts(s, null, "shapes")}.`), grid);
  }
}

function paretoPanel(m, s, n) {
  const p = point(m, n, s), has = p && Object.keys(p.pareto || {}).length > 0;
  const W = 320, H = 236, L = 40, R = 10, T = 10, B = 34, X0 = -4, X1 = 4, Y0 = -3, Y1 = 1;
  const x = v => L + (Math.log2(v) - X0) / (X1 - X0) * (W - L - R);
  const y = v => T + (1 - (Math.log2(v) - Y0) / (Y1 - Y0)) * (H - T - B);
  const clampX = v => Math.min(Math.max(v, 2 ** X0), 2 ** X1), clampY = v => Math.min(Math.max(v, 2 ** Y0), 2 ** Y1);
  const fig = el("figure");
  fig.append(el("figcaption", {}, `${m.name}, d_model = ${m.dm}`),
    el("div", {class: "sub"}, has ? `dpe: added error ${fmt(p.err.dpe.mean)}${PCT}, ADP ${sci(p.adp_dpe)} tiles × µs`
      : `No point at n = ${n}: ` + (p ? "the ADP study has no build of this length." : "no run of this length.")));
  const svg = el("svg", {class: "chart", viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": `ADP and added error against dpe for ${m.name}, n = ${n}, crossbar ${SIZE_NAME(s)}`}, undefined, true);
  svg.append(el("rect", {class: "good", x: x(2 ** X0), y: y(1), width: x(1) - x(2 ** X0), height: y(2 ** Y0) - y(1)}, undefined, true),
    el("rect", {class: "bad", x: x(1), y: y(2 ** Y1), width: x(2 ** X1) - x(1), height: y(1) - y(2 ** Y1)}, undefined, true));
  for (const v of [1 / 16, 1 / 4, 1, 4, 16]) {
    svg.append(el("line", {class: "grid", x1: x(v), x2: x(v), y1: T, y2: H - B}, undefined, true),
      el("text", {x: x(v), y: H - B + 15, "text-anchor": "middle"}, v < 1 ? `1/${1 / v}` : String(v), true));
  }
  for (const v of [1 / 8, 1 / 4, 1 / 2, 1, 2]) {
    svg.append(el("line", {class: "grid", x1: L, x2: W - R, y1: y(v), y2: y(v)}, undefined, true),
      el("text", {x: L - 6, y: y(v) + 3.5, "text-anchor": "end"}, v < 1 ? `1/${1 / v}` : String(v), true));
  }
  svg.append(el("line", {class: "ref", x1: x(1), x2: x(1), y1: T, y2: H - B}, undefined, true),
    el("line", {class: "ref", x1: L, x2: W - R, y1: y(1), y2: y(1)}, undefined, true),
    el("text", {class: "corner", x: x(1) - 4, y: H - B - 5, "text-anchor": "end"}, "better in both", true),
    el("text", {x: 9, y: (T + H - B) / 2, "text-anchor": "middle", transform: `rotate(-90 9 ${(T + H - B) / 2})`},
      "added error ÷ dpe", true),
    el("text", {class: "corner", x: W - R - 4, y: T + 11, "text-anchor": "end"}, "worse in both", true),
    el("text", {x: (L + W - R) / 2, y: H - 3, "text-anchor": "middle"}, "ADP ÷ ADP of dpe", true));
  const tip = el("div", {class: "tip", hidden: ""});
  fig.append(svg, tip);
  if (!has) return fig;
  const rows = [["dpe", 1, 1, `dpe: added error ${fmt(p.err.dpe.mean)}${PCT}, ADP ${sci(p.adp_dpe)} tiles × µs`, "the reference"]];
  for (const i of PARETO) {
    const v = p.pareto[i.id];
    if (v) rows.push([i.id, v.x, v.y, `${i.id}: ADP ${v.x.toFixed(2)}× dpe, added error ${v.y.toFixed(2)}× dpe ` +
      `(${fmt(p.err[i.id].mean)}${PCT})`, WORD[v.verdict]]);
  }
  for (const [id, vx, vy, text, word] of rows) {
    const cx = x(clampX(vx)), cy = y(clampY(vy));
    svg.append(mark(id, cx, cy));
    const hit = el("circle", {cx, cy, r: 11, fill: "transparent", tabindex: "0", "aria-label": `${text}; ${word}`}, undefined, true);
    const show = () => {
      tip.replaceChildren(el("div", {class: "t"}, `${m.name}, n = ${n}, crossbar ${SIZE_NAME(s)}`), el("div", {}, text), el("div", {}, word));
      tip.hidden = false;
      const b = svg.getBoundingClientRect();
      tip.style.left = Math.min(Math.max(cx / W * b.width - 80, 4), fig.clientWidth - tip.offsetWidth - 4) + "px";
      tip.style.top = (b.height * 0.08) + "px";
    };
    hit.addEventListener("pointerenter", show);
    hit.addEventListener("focus", show);
    hit.addEventListener("pointerleave", () => { tip.hidden = true; });
    hit.addEventListener("blur", () => { tip.hidden = true; });
    svg.append(hit);
  }
  return fig;
}

let limit = 1;

function compare() {
  const t = document.getElementById("cmp");
  const head = el("tr");
  head.append(el("th", {}, "n"), el("th", {class: "num"}, "floor"), ...SHOWN.map(id => el("th", {class: "num"}, id)),
    el("th", {class: "num"}, "error precision bits"), el("th", {}, "similar?"));
  const thead = el("thead");
  thead.append(head);
  const body = el("tbody");
  let similar = 0, shapes = 0;
  for (const m of MODELS) {
    const g = el("tr", {class: "group"});
    g.append(el("td", {colspan: SHOWN.length + 4}, `${m.name}, d_model = ${m.dm}`));
    body.append(g);
    for (const n of m.ns) {
      const p = point(m, n), tr = el("tr");
      tr.append(el("td", {class: "num"}, String(n)),
        el("td", {class: "num"}, p && p.floor !== null ? `${fmt(p.floor)}${PCT}` : "–"),
        ...SHOWN.map(id => el("td", {class: "num"}, p && p.err[id] ? `${fmt(p.err[id].mean)}${PCT}` : "–")));
      const td = el("td"), star = m === MODELS[0] && n === m.ns[0] ? "*" : "";
      if (p && p.bits !== null) {
        const ok = p.bits <= limit + 1e-9;
        tr.append(el("td", {class: "num"}, `${p.bits.toFixed(2)}${star}`));
        td.append(el("span", {class: "chip " + (ok ? "yes" : "no")}, ok ? "yes" : "no"));
        shapes++; if (ok) similar++;
      } else tr.append(el("td", {class: "num"}, "–"));
      tr.append(td);
      body.append(tr);
    }
    if (m === MODELS[0]) body.append(example(m));
  }
  t.replaceChildren(thead, body);
  document.getElementById("sum").textContent =
    `Crossbar size ${SIZE_NAME(size)}: similar accuracy at ${similar} of ${shapes} shapes.`;
}

function example(m) {
  // the note marked *: the error precision bits of the first row of the first model, read as an example
  const n = m.ns[0], p = point(m, n), e = COMPARED.map(id => [id, p.err[id].mean]).sort((a, b) => b[1] - a[1]);
  const [hi, lo] = [e[0], e[e.length - 1]];
  const tr = el("tr", {class: "note"});
  tr.append(el("td", {colspan: SHOWN.length + 4},
    `* Example, ${m.name} at n = ${n}: ${hi[0]} ${fmt(hi[1])}${PCT} ÷ ${lo[0]} ${fmt(lo[1])}${PCT} ≈ ${p.ratio.toFixed(3)}, ` +
    `and log2(${p.ratio.toFixed(3)}) = ${p.bits.toFixed(2)} bit. So ${hi[0]} works as if it keeps ${p.bits.toFixed(2)} bit ` +
    `less precision than ${lo[0]}.`));
  return tr;
}

function allValues() {
  const t = document.getElementById("all");
  const head = el("tr");
  head.append(el("th", {}, "model"), el("th", {class: "num"}, "d_model"), el("th", {class: "num"}, "n"),
    el("th", {class: "num"}, "floor (%)"), ...IMPLS.map(i => el("th", {class: "num"}, `${label(i)} (%)`)));
  const thead = el("thead");
  thead.append(head);
  const body = el("tbody");
  for (const p of pts()) {
    const tr = el("tr");
    tr.append(el("td", {}, MODELS.find(m => m.id === p.model).name), el("td", {class: "num"}, String(p.dm)), el("td", {class: "num"}, String(p.n)),
      el("td", {class: "num"}, p.floor !== null ? fmt(p.floor) : "–"),
      ...IMPLS.map(i => el("td", {class: "num"}, p.err[i.id] ? fmt(p.err[i.id].mean) : "–")));
    body.append(tr);
  }
  t.replaceChildren(thead, body);
}

function render() {
  for (const b of document.querySelectorAll("#szpick button")) b.setAttribute("aria-pressed", String(b.dataset.size === size));
  compare(); allValues();
}
document.getElementById("nsets").textContent = String(DATA.seeds.length);
document.getElementById("limit").addEventListener("input", ev => {
  const v = parseFloat(ev.target.value);
  if (v >= 0) { limit = v; compare(); }
});
for (const s of document.querySelectorAll(".k")) s.textContent = String(DATA.seeds.length);
for (const b of document.querySelectorAll("#szpick button")) b.addEventListener("click", () => {
  size = b.dataset.size;
  try { localStorage.setItem("acc-size", size); } catch (e) {}
  render();
});
legend();
groups();
nPick();
paretoGroups();
render();
</script>
"""


if __name__ == "__main__":
    sys.exit(main())
