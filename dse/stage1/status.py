#!/usr/bin/env python3
"""status.py — the plan of the revised DSE stage 1 and its state. The default output is a summary: the crossbars and
workloads, and for each crossbar the runs required, the runs done and the caches. -v adds each point, the templates
and the frozen tables of the first stage 1.
Plan (dsp_study/exp.md D20): the 9 configs and the 6 attention shapes of dse/space.py, each shape as the DPE-based head
WITH the output projection (the templates dsp_study/dpe/*.v, to be copied to dse/stage1/rtl/), and the 4 FC GEMVs
(gemm_top). A point = one workload at one config; a run = one seed (11, 13, 17) of a point; one synthesis for each
point. Revised points: RUNS (the folder of the new driver, which does not exist yet, so no run is done). First stage 1:
the frozen tables dse/results/stage1/new/*_vtr_results_new.csv (the head with NO output projection, and the FC GEMVs);
their run folders are not in this repository.
Cache: a netlist after synthesis of the same circuit text, from a DPE-based build of the DSP study (the text check of
dsp_study/status.py). The two arch files differ only in the start column of the crossbar, so one netlist serves both.
The script writes the tops of today to a scratch folder of dsp_study/work/tmp, removes it, and changes nothing else.
  python3 dse/stage1/status.py [-v] [--selftest]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent                          # dse/stage1/
ROOT = HERE.parents[1]                                           # the repository
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "dse"))
import space  # noqa: E402  (dse/space.py: CONFIGS, SHAPES, FC_SHAPES)

_spec = importlib.util.spec_from_file_location("dsp_status", ROOT / "dsp_study" / "status.py")
ds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ds)                                     # the DSP study: its runs, text check and mapping

RUNS = HERE / "work" / "runs"                                    # the run folders of the revised driver (not made yet)
RTL = HERE / "rtl"                                               # the templates of the revised driver (not made yet)
TEMPLATES = ROOT / "dsp_study" / "dpe"
REFERENCE = ROOT / "rtl" / "vtr"                                 # the frozen RTL that the first stage 1 used
FROZEN = ROOT / "dse" / "results" / "stage1" / "new"
CONFIGS = [f"{r}x{c}" for r, c in space.CONFIGS]
ATT = [(ds.run.mapping.slug(name), name, n, dm, d) for name, n, dm, d in space.SHAPES]
FC = [(f"fc_{k}x{n}", f"FC {k}x{n}") for _, k, n in space.FC_SHAPES]
WORKS = [f"attention_o_{slug}" for slug, *_ in ATT] + [w for w, _ in FC]       # the run folders of one config
NAME = {slug: name for slug, name, *_ in ATT}
SHAPE = {slug: (n, dm, d) for slug, _, n, dm, d in ATT}
LABEL = {"vit_b_16": "ViT-B/16", "deit_t": "DeiT-T", "bert_base": "BERT-base", "bert_tiny": "BERT-Tiny",
         "jetformer_150p": "Jet-150P", "jetformer_jetclass": "Jet-JetCl"}
MODULE = re.compile(r"^module\s+(\w+)\b.*?^endmodule\b", re.M | re.S)


def frozen(attn: Path | None = None, fc: Path | None = None) -> dict:
    """(config, workload) -> dict(seeds, fmax, ok, here) from the frozen tables of the first stage 1. here: its run
    folder is in this repository."""
    out = {}
    for f, kind in ((attn or FROZEN / "attn_vtr_results_new.csv", "att"), (fc or FROZEN / "fc_vtr_results_new.csv", "fc")):
        if not Path(f).is_file():
            continue
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                w = ds.run.mapping.slug(r["shape"]) if kind == "att" else f"fc_{r['K']}x{r['N']}"
                folder = r.get("dir") or r.get("run_dir") or ""
                out[(r["config"], w)] = dict(seeds=[s for s in (r.get("seeds") or "").split(";") if s],
                                             fmax=float(r["fmax_mhz"]) if r.get("fmax_mhz") else None,
                                             ok=r.get("ok") == "1", here=bool(folder) and (ROOT / folder).is_dir())
    return out


def frozen_cell(r: dict | None) -> str:
    """The cell of a frozen build: the count of its counted seeds (* = not the seeds 11, 13, 17; x = not ok)."""
    if r is None:
        return "-"
    return f"{len(r['seeds'])}" + ("*" if r["seeds"] != [str(s) for s in ds.SEEDS] else "") + ("" if r["ok"] else " x")


def revised(config: str, work: str, runs: Path | None = None) -> str:
    """The state of a revised build: '-' while it has no run folder (the driver of RUNS is not made yet)."""
    return "folder" if ((runs or RUNS) / config / work).is_dir() else "-"


def att_cell(p: dict, rev: str) -> str:
    """The cell of a revised attention build: map! when the mapping stops it; else its revised state, c = a cache."""
    if p["map"] != "ready":
        return "map!"
    return rev + (" c" if p["cache"] else "")


def modules(folder: Path) -> dict:
    """name -> text of each module of the .v files of a folder (and its subfolders)."""
    out = {}
    for f in sorted(folder.rglob("*.v")) if folder.is_dir() else []:
        for m in MODULE.finditer(f.read_text(errors="replace")):
            out.setdefault(m.group(1), m.group(0))
    return out


def compare(templates: Path, reference: Path) -> tuple:
    """(identical, different, new): the module names of the templates by their text against the reference folder."""
    t, r = modules(templates), modules(reference)
    same = sorted(n for n in t if n in r and t[n] == r[n])
    diff = sorted(n for n in t if n in r and t[n] != r[n])
    new = sorted(n for n in t if n not in r)
    return same, diff, new


def shared(config: str, n: int, dm: int, d: int) -> bool:
    """True when an attention point of stage 1 is also a DPE-based build of the DSP-study plan (the same circuit)."""
    return n in ds.BUILD_NS and d == ds.D and dm in ds.planned("dpe", config)


def summary(att: dict, runs: Path | None = None) -> list:
    """The rows of the summary: one for each config, then 'total'. Each row: points (the attention shapes and the FC
    GEMVs); runs (points x seeds); done (0: no driver writes records yet); todo; caches (the attention points with a
    netlist after synthesis of the same circuit) and names (their shapes); stop (the attention points that the
    mapping stops); folders (the revised run folders that exist); syn (the syntheses to do: the points with no cache);
    more (the attention points with no cache that a point of the DSP-study plan gives a cache)."""
    out = []
    for key in CONFIGS + ["total"]:
        cs = CONFIGS if key == "total" else [key]
        keys = [(c, slug) for c in cs for slug, *_ in ATT]
        n = len(cs) * len(WORKS)
        cached = [k for k in keys if att[k]["cache"]]
        out.append(dict(key=key, points=n, runs=n * len(ds.SEEDS), done=0, todo=n * len(ds.SEEDS), caches=len(cached),
                        names=[NAME[s] for s in NAME if any(k[1] == s for k in cached)],
                        stop=sum(1 for k in keys if att[k]["map"] != "ready"),
                        folders=sum(1 for c in cs for w in WORKS if revised(c, w, runs) != "-"), syn=n - len(cached),
                        more=[k for k in keys if not att[k]["cache"] and shared(k[0], *SHAPE[k[1]])]))
    return out


def where(keys: list) -> str:
    """'<shapes> at <configs>' for a list of (config, slug), one group for each set of configs; the shapes and the
    configs in the order of dse/space.py."""
    by = {}
    for slug in [s for s in NAME if any(k[1] == s for k in keys)]:
        cfgs = tuple(c for c in CONFIGS if (c, slug) in keys)
        by.setdefault(cfgs, []).append(NAME[slug])
    return "; ".join(f"{', '.join(names)} at {', '.join(cfgs)}" for cfgs, names in by.items())


def show_summary(att: dict, old: dict) -> None:
    rows = summary(att)
    print(f"Revised DSE stage 1 (dsp_study/exp.md D20): seeds {', '.join(map(str, ds.SEEDS))}")
    print(f"  crossbars: {', '.join(CONFIGS)}")
    print(f"  attention: {', '.join(NAME.values())}\n             (the DPE-based head of dsp_study/dpe/ with the "
          "output projection)")
    print(f"  FC GEMV:   K x N = {', '.join(w[3:] for w, _ in FC)} (gemm_top)\n")
    head = f"{'crossbar':<10}{'points':>7}{'runs':>6}{'done':>6}{'to do':>7}{'caches':>8}  note"
    text = []
    for x in rows:
        notes = []
        if x["key"] != "total":
            notes += [f"caches: {', '.join(x['names'])}"] if x["names"] else []
            notes += [f"the mapping stops {x['stop']} attention points"] if x["stop"] else []
        text.append(f"{x['key']:<10}{x['points']:>7}{x['runs']:>6}{x['done']:>6}{x['todo']:>7}{x['caches']:>8}  "
                    f"{'; '.join(notes)}".rstrip())
    line = "-" * max(map(len, [head] + text))
    print("\n".join([head, line] + text[:-1] + [line, text[-1]]))
    t = rows[-1]
    print(f"\nA point is one workload at one crossbar ({len(ATT)} attention shapes and {len(FC)} FC GEMVs at each). "
          "A run is one seed of a point.")
    print(f"Caches: {t['caches']} now, netlists of the DSP study (the same circuit). The DSP-study plan adds "
          f"{len(t['more'])}:\n  {where(t['more']) or '-'}.")
    print(f"To do, with one synthesis for each point: {t['syn']} syntheses ({t['syn'] - len(t['more'])} after the "
          f"DSP-study plan) and {t['todo']} VPR runs.\nThe driver is not made yet.")
    stop = [k for k, p in att.items() if p["map"] != "ready"]
    for why in sorted({ds.reason(att[k]["map"]) for k in stop}):
        cfgs = [c for c in CONFIGS if any(k[0] == c and ds.reason(att[k]["map"]) == why for k in stop)]
        print(f"The mapping stops the attention points at {', '.join(cfgs)}: {why[:120]}.")
    if t["folders"]:
        print(f"{t['folders']} revised run folders exist; this script does not read their records yet.")
    print(f"Open (D20): the FPGA of the rerun. On the DSE FPGA, the FC points keep their first results "
          f"({len(CONFIGS) * len(FC) * len(ds.SEEDS)} runs fewer).")
    rs = list(old.values())
    print(f"First stage 1 (frozen; the head with no output projection): {sum(1 for r in rs if r['ok'])} of {len(rs)} "
          "points ok; the revised attention points cannot use them.")
    print("Each point, the templates and the first stage 1: python3 dse/stage1/status.py -v")


def details(att: dict, old: dict) -> None:
    cols = [(slug, LABEL.get(slug, slug)) for slug, *_ in ATT] + [(w, f"FC{w[3:]}") for w, _ in FC]
    print()
    same, diff, new = compare(TEMPLATES, REFERENCE)
    print(f"Templates: {TEMPLATES.relative_to(ROOT)}/*.v; against {REFERENCE.relative_to(ROOT)}: {len(same)} modules "
          f"identical, {len(diff)} different ({', '.join(diff)}), {len(new)} new ({', '.join(new)})")
    have = sorted(RTL.glob("*.v")) if RTL.is_dir() else []
    print(f"Copy in {RTL.relative_to(ROOT)}/: " + (f"{len(have)} files" if have else "not made yet") + f"; run folders "
          f"{RUNS.relative_to(ROOT)}/: " + ("present" if RUNS.is_dir() else "not made yet") + "\n")

    print("Each revised point. cell: - = no run; c = a cache (a netlist after synthesis of the same circuit, from the DSP "
          "study);\n      map! = the mapping of today stops the point (see below)\n")
    head = f"{'config':<9}" + "".join(f"{lab:>11}" for _, lab in cols)
    print(head)
    print("-" * len(head))
    for c in CONFIGS:
        cells = [att_cell(att[(c, slug)], revised(c, f"attention_o_{slug}")) for slug, *_ in ATT]
        cells += [revised(c, w) for w, _ in FC]
        print(f"{c:<9}" + "".join(f"{x:>11}" for x in cells))
    stop = [(c, slug) for (c, slug), p in att.items() if p["map"] != "ready"]
    for why in sorted({ds.reason(att[k]["map"]) for k in stop}):
        hit = [k for k in stop if ds.reason(att[k]["map"]) == why]
        cfgs = sorted({c for c, _ in hit}, key=CONFIGS.index)
        shp = sorted({LABEL[s] for _, s in hit})
        print(f"  map! {len(hit)} points ({', '.join(shp)} at {', '.join(cfgs)}): {why[:140]}")
    if stop:
        print("  These are rules of the DSP side of the DSP study's mapping; the DPE-based head itself has no such limit"
              " (D19, D20).")

    print("\nFirst stage 1 (frozen tables; the head with NO output projection, and the FC GEMVs). cell: counted seeds "
          "(* = seeds 11, 31, 47)\n")
    print(head)
    print("-" * len(head))
    for c in CONFIGS:
        print(f"{c:<9}" + "".join(f"{frozen_cell(old.get((c, w))):>11}" for w, _ in cols))
    rows = [r for r in old.values()]
    print(f"\nFirst stage 1: {len(rows)} points in the tables, {sum(1 for r in rows if r['ok'])} ok; run folders in this "
          f"repository: {sum(1 for r in rows if r['here'])} (no netlist of the first stage 1 is here to use again).")
    print("The attention points are of the head with no output projection, so the revised stage 1 cannot use them. The FC"
          " GEMV is\ngemm_top, whose text the templates keep (dsp_study/dpe/proj.v), so the FC results stand on the DSE "
          "FPGA; on the FPGA of\nthe DSP study the 36 FC points need new runs (stage 1: synthesis 1 min and VPR 3 min at "
          "the most for each).")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-v", "--verbose", action="store_true", help="add each point, the templates and the first stage 1")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    procs = ds.processes()
    scratch = ROOT / "dsp_study" / "work" / "tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="status_stage1_") as t:
        att = {(c, slug): ds.point("dpe", c, dm, procs, Path(t), n=n, d=d) for c in CONFIGS for slug, _, n, dm, d in ATT}
    old = frozen()
    show_summary(att, old)
    if a.verbose:
        details(att, old)
    return 0


def selftest() -> int:
    """The functions of the state on made files: the frozen tables, their cells, the revised state, the module
    comparison and the cell of an attention build."""
    base = ROOT / "dsp_study" / "work" / "tmp"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base, prefix="status_stage1_selftest_") as t:
        t = Path(t)
        a, f = t / "attn.csv", t / "fc.csv"
        a.write_text("shape,config,fmax_mhz,seeds,ok,dir\nViT-B/16,64x64,101.7,11;13;17,1,v3/work/vtr/dse/x\n"
                     "BERT-Tiny,128x64,,11;13,0,\n")
        f.write_text("config,K,N,fmax_mhz,seeds,ok,run_dir\n512x64,2048,256,90.0,11;31;47,1,dsp_study\n")
        old = frozen(a, f)
        assert set(old) == {("64x64", "vit_b_16"), ("128x64", "bert_tiny"), ("512x64", "fc_2048x256")}
        assert old[("64x64", "vit_b_16")]["here"] is False and old[("512x64", "fc_2048x256")]["here"] is True
        assert old[("128x64", "bert_tiny")]["fmax"] is None and old[("128x64", "bert_tiny")]["ok"] is False
        assert frozen_cell(old[("64x64", "vit_b_16")]) == "3" and frozen_cell(old[("512x64", "fc_2048x256")]) == "3*"
        assert frozen_cell(old[("128x64", "bert_tiny")]) == "2* x" and frozen_cell(None) == "-"
        assert frozen(t / "none.csv", t / "none2.csv") == {}                       # no table: no build

        assert revised("128x64", "fc_512x128", t / "runs") == "-"
        (t / "runs" / "128x64" / "fc_512x128").mkdir(parents=True)
        assert revised("128x64", "fc_512x128", t / "runs") == "folder"
        ready = dict(map="ready", cache=None)
        assert att_cell(ready, "-") == "-" and att_cell(dict(ready, cache=Path("n")), "-") == "- c"
        assert att_cell(dict(map="the mapping stops: x", cache=Path("n")), "-") == "map!"

        tp, rf = t / "templates", t / "reference"
        tp.mkdir()
        (rf / "sub").mkdir(parents=True)
        (tp / "a.v").write_text("module same(input a);\nendmodule\nmodule changed(input a);\n  // new\nendmodule\n"
                                "module added(input a);\nendmodule\n")
        (rf / "sub" / "b.v").write_text("module same(input a);\nendmodule\nmodule changed(input a);\nendmodule\n")
        assert compare(tp, rf) == (["same"], ["changed"], ["added"])
        assert compare(tp, t / "none") == ([], [], ["added", "changed", "same"])   # no reference: each module is new
        assert compare(t / "none", rf) == ([], [], [])

        n0 = ds.BUILD_NS[0]                                                      # the n of the DSP-study builds (D22)
        assert shared("128x64", n0, 128, 64) and shared("512x256", n0, 768, 64) and shared("64x64", n0, 128, 64)
        assert not shared("128x128", n0, 128, 64), "128x128 is not a crossbar of the DSP study"
        assert not shared("128x64", 128, 128, 64) or 128 in ds.BUILD_NS, "an n that the DSP study does not build"
        assert not shared("128x64", n0, 128, 16) and not shared("128x64", n0, 64, 64), "another d or d_model"
        assert shared("256x64", n0, 192, 64), "the DSP study builds the DPE-based head at each d_model (D23)"
        att = {(c, s): dict(map="ready", cache=None) for c in CONFIGS for s, *_ in ATT}
        rows = summary(att, t / "no_runs")
        assert [r["key"] for r in rows] == CONFIGS + ["total"]
        n1, s1 = len(ATT) + len(FC), len(ds.SEEDS)
        assert all((r["points"], r["runs"], r["done"], r["todo"], r["caches"], r["syn"], r["stop"], r["folders"])
                   == (n1, n1 * s1, 0, n1 * s1, 0, n1, 0, 0) for r in rows[:-1])
        tot = rows[-1]
        assert (tot["points"], tot["runs"], tot["syn"]) == (len(CONFIGS) * n1, len(CONFIGS) * n1 * s1, len(CONFIGS) * n1)
        want = sorted((c, s) for c in ds.SIZES for s, _, n, dm, d in ATT
                      if n in ds.BUILD_NS and d == ds.D and dm in ds.planned("dpe", c))
        assert sorted(tot["more"]) == want, "the stage-1 heads that the DSP study builds"
        att[("128x64", "bert_tiny")]["cache"] = Path("n")
        att[("512x128", "bert_base")]["cache"] = Path("n")
        att[("64x64", "vit_b_16")]["cache"] = Path("n")
        for s, *_ in ATT:
            att[("256x256", s)]["map"] = "the mapping stops: head x at 256x256: B_kv a multiple of Q = 32"
        rows = {r["key"]: r for r in summary(att, t / "runs")}
        assert rows["128x64"]["caches"] == 1 and rows["128x64"]["names"] == ["BERT-Tiny"] and rows["128x64"]["syn"] == n1 - 1
        assert rows["128x64"]["folders"] == 1, "the run folder 128x64/fc_512x128 made above"
        assert rows["256x256"]["stop"] == len(ATT) and rows["256x256"]["caches"] == 0
        tot = rows["total"]
        assert (tot["caches"], tot["syn"], tot["stop"], len(tot["more"])) == (3, len(CONFIGS) * n1 - 3, len(ATT), len([k for k in want if k not in {("128x64", "bert_tiny"), ("512x128", "bert_base"), ("64x64", "vit_b_16")}]))
        assert ("128x64", "bert_tiny") not in tot["more"] and ("64x64", "vit_b_16") not in tot["more"]
        assert where([("128x64", "bert_tiny"), ("512x64", "bert_base"), ("128x64", "bert_base"),
                      ("512x64", "bert_tiny")]) == "BERT-base, BERT-Tiny at 128x64, 512x64"
        assert where([("512x64", "bert_tiny"), ("128x64", "bert_base")]) == "BERT-base at 128x64; BERT-Tiny at 512x64"
        assert where([]) == ""
    print("selftest ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
