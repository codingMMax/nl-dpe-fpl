#!/usr/bin/env python3
"""run.py — the study's one command (README.md): a variant's block at a shape through gen (the launch file), sim (the
cycles: the legacy simulator for the DPE-based variant, iverilog with every output word checked for the hybrid and
DSP-based ones) and vtr (the flow on the study's arch, one seed, the gates); a sweep with the VTR builds as parallel
processes; the table of the runs, to the terminal or as CSV for results/.
  run.py gen|sim|vtr|all <dpe|hybrid|dsp|all> <block> <shape> [--dpe 128x64] [--seed 11] [--util none]
  run.py sweep gen|sim|vtr|all [--variant all] [--blocks dimm_qk,softmax] [--shapes bert_tiny,256x768x64|sweep] [--jobs 8]
                               [--dpe 128x64] [--seed 11] [--util none]
  run.py table [--json FILE] [--csv FILE]
Blocks: proj dimm_qk dimm_pv softmax attention with a head (bert_tiny bert_base vit_b_16 deit_t jetformer_150p
jetformer_jetclass); standalone softmax SxNxD; the EXP/LOG unit nl exp|log. A variant a block does not have is
reported as n/a and skipped. --util: one full VTR flow run for each entry (default none: one run, no retry).
Runs: work/runs/<variant>/<RxC>/<block>_<size>/ (result.json, sim/, elab.log, s<seed>/, driver.log); launch files
work/gen/<variant>/<RxC>/<block>_<size>.v. Every run file is under dsp_study/work/, which git does not track."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent             # dsp_study/scripts/
STUDY = HERE.parent                                # dsp_study/
ROOT = STUDY.parent                                # the repository
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
TMP = STUDY / "work" / "tmp"
TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(TMP))
for _p in (HERE, STUDY / "tb"):
    sys.path.insert(0, str(_p))
import arch  # noqa: E402
import gen  # noqa: E402
import mapping  # noqa: E402
import vtr  # noqa: E402

RUNS = STUDY / "work" / "runs"
STEPS = ("gen", "sim", "vtr", "all")
CSV_COLS = ["variant", "block", "size", "dpe_size", "shape", "xbar", "dsp", "clb", "mem", "io", "device", "tiles",
            "fmax_mhz", "cycles", "us", "cycles_source", "run_dir", "note"]


def folder(variant: str, R: int, C: int, blk: dict) -> Path:
    return RUNS / variant / f"{R}x{C}" / f"{blk['block']}_{blk['size']}"


def save(d: Path, key: str, value) -> None:
    d.mkdir(parents=True, exist_ok=True)
    f = d / "result.json"
    cur = json.loads(f.read_text()) if f.exists() else {}
    cur[key] = value
    f.write_text(json.dumps(cur, indent=1, default=str) + "\n")


def record(variant: str, blk: dict, R: int, C: int) -> dict:
    v = blk["variants"][variant]
    return dict(variant=variant, block=blk["block"], size=blk["size"], title=blk["title"], shape=blk["shape"], R=R, C=C,
                params=v["params"], expected=v["expected"], status=v["status"])


# ---- gen ----------------------------------------------------------------------------------------------------------------
def do_gen(variant: str, blk: dict, R: int, C: int) -> dict:
    d = folder(variant, R, C, blk)
    save(d, "shape", record(variant, blk, R, C))
    v = blk["variants"][variant]
    if v["status"] != "ready":
        r = dict(ok=False, error=v["status"])
    else:
        try:
            r = gen.emit(variant, blk["block"], blk["size"], blk["point"], R, C, v["params"])
            r = dict(ok=True, top=r["top"], path=str(r["path"]), module=r["module"])
        except (ValueError, FileNotFoundError) as e:       # a block whose file is not written yet (the heads)
            r = dict(ok=False, error=str(e))
    save(d, "gen", r)
    return r


def generated(variant: str, blk: dict, R: int, C: int) -> dict:
    """The launch file of the block, written again from the RTL files and the mapping: a stored one can be out of date."""
    return do_gen(variant, blk, R, C)


# ---- sim ----------------------------------------------------------------------------------------------------------------
def do_sim(variant: str, blk: dict, R: int, C: int, seed: int) -> dict:
    d = folder(variant, R, C, blk)
    g = generated(variant, blk, R, C)
    if not g.get("ok"):
        save(d, "sim", dict(ok=False, error=g.get("error")))
        return dict(ok=False, error=g.get("error"))
    p = blk["variants"][variant]["params"]
    t0 = time.time()
    try:
        if blk["block"] == "nl":                                   # the EXP/LOG unit: iverilog for both variants
            import check_nl
            r = check_nl.shape_case(**p, unit=("nl_clb" if variant == "dsp" else "nl_acam"), seed=seed, out=d / "sim",
                                    src=[Path(g["path"])])
            r["source"] = "iverilog: every output byte against the form; one window, then a stream of 32"
        elif variant == "dpe" or (variant == "hybrid" and blk["block"] == "proj"):
            # the legacy simulator's cycle-exact models; the Hybrid projection is the same kernel (hybrid/proj.v =
            # dpe/proj.v)
            import dpe_cycles as cyc
            if blk["block"].startswith("dimm"):
                r = dict(cyc.dimm(p), source="sim/legacy DimmTile model: one job go -> done, operands loaded first")
            elif blk["block"] == "softmax":
                r = dict(cyc.softmax(p), source="sim/legacy softmax + acc models, scores and o_part always ready: start -> run_done")
            elif blk["block"] == "proj":
                r = dict(cyc.proj(p, blk["shape"]["n"]),
                         source="sim/legacy gemm_top model: the token rows back to back, one pass each, start -> last plane out")
            elif blk["block"] == "attention_o":
                r = dict(cyc.attention_o(blk["size"], R, C),
                         source="sim/legacy head model for att_head, then the schedule of o_planes and gemm_top: start -> done")
            else:
                r = dict(cyc.attention(blk["size"], R, C), source="sim/legacy head model: the controller's start -> done")
        elif blk["block"].startswith("dimm"):
            import check_dimm
            r = check_dimm.shape_case(**p, seed=seed, out=d / "sim", src=[Path(g["path"])])
            r["source"] = ("iverilog: every word of C, row-major, against the integer reference; cycles = one job from its "
                           "start to its last word, period = jobs back to back")
        elif blk["block"] == "proj":
            import check_proj
            r = check_proj.shape_case(**p, seed=seed, out=d / "sim", src=[Path(g["path"])])
            r["gemm_cycles"], r["cycles"] = r["cycles"], r["total_cycles"]     # the block: start -> the last Y row out
            r["source"] = ("iverilog: every Y byte against sat8(X W >> SHIFT); start -> the last Y row, X and W preloaded "
                           "(gemm_cycles: the GEMM alone)")
        elif blk["block"] == "softmax":
            import check_softmax
            r = check_softmax.shape_case(**p, seed=seed, out=d / "sim", src=[Path(g["path"])])
            r["source"] = "iverilog with rtl/sim/dpe_nldpe.v: every P and O word against the integer reference; start -> done"
        elif blk["block"] == "attention_o":                        # a head with the output projection
            import check_attention_o
            r = check_attention_o.shape_case(variant, **p, seed=seed, out=d / "sim")
            r["source"] = "iverilog: every Y word against the reference; start -> done"
        elif blk["block"] == "attention":                          # the hybrid and the DSP-based head, end to end
            import check_attention
            # the hybrid head simulates on the sim twins of gemm_top and the crossbar (rtl/sim, -DSIM), which the
            # generated VTR circuit does not hold; the DSP-based head runs the generated circuit itself
            r = check_attention.shape_case(variant, **p, seed=seed, out=d / "sim",
                                           src=None if variant == "hybrid" else [Path(g["path"])])
            r["source"] = ("iverilog" + (" with rtl/sim/gemm_top.v and rtl/sim/dpe_nldpe.v" if variant == "hybrid" else "")
                           + ": every O word against the integer reference of the projections and the core; start -> done, "
                           "the weights preloaded, the token rows streamed from start")
        else:
            raise NotImplementedError(f"no testbench for {variant} {blk['block']}")
        r["ok"] = not r.get("wrong", 0)
    except Exception as e:                   # noqa: BLE001  (recorded; a sweep goes on)
        r = dict(ok=False, error=f"{type(e).__name__}: {e}")
    r["wall_s"] = round(time.time() - t0, 1)
    save(d, "sim", r)
    return r


# ---- vtr ----------------------------------------------------------------------------------------------------------------
def do_vtr(variant: str, blk: dict, R: int, C: int, seed: int, util: tuple = vtr.ONE) -> dict:
    d = folder(variant, R, C, blk)
    g = generated(variant, blk, R, C)
    if not g.get("ok"):
        save(d, "vtr", dict(ok=False, error=g.get("error")))
        return dict(ok=False, error=g.get("error"))
    r = vtr.build(Path(g["path"]), g["top"], arch.both(R, C), d, seed, blk["variants"][variant]["expected"], util)
    save(d, "vtr", r)
    return r


# ---- reporting ------------------------------------------------------------------------------------------------------------
def line(d: Path) -> str:
    f = d / "result.json"
    if not f.exists():
        return f"{d.name}: no result"
    r = json.loads(f.read_text())
    sh, g, s, v = r.get("shape", {}), r.get("gen"), r.get("sim"), r.get("vtr")
    parts = [f"{sh.get('variant', '?'):<6} {d.name:<28}"]
    if g and not g.get("ok"):
        parts.append(f"gen: {g.get('error')}")
    if s:
        parts.append(f"sim: {s.get('cycles')} cycles" + (f", {s.get('wrong')} wrong" if "wrong" in s else "")
                     + ("" if s.get("ok") else f" FAIL {s.get('error', '')}"))
    if v:
        res = (v.get("flow") or {}).get("resources") or {}
        fm = (v.get("flow") or {}).get("fmax_mhz")
        cyc = (s or {}).get("cycles")
        us = f", {cyc / fm:.2f} us" if (fm and cyc) else ""
        if fm:
            parts.append(f"vtr: {'ok' if v.get('ok') else 'FAIL ' + str(v.get('error'))}, {v.get('gates', {}).get('device', '?')}, "
                         f"clb {res.get('clb')}, dpe {res.get('wc')}, dsp {res.get('dsp_top')}, mem {res.get('memory')}, "
                         f"io {res.get('io')}, tiles {v.get('tiles')}, {fm:.1f} MHz{us}")
        else:
            parts.append(f"vtr: FAIL {v.get('error')}")
        if v.get("target_utilization") is not None:
            parts.append(f"util {v['target_utilization']}")
    return " | ".join(parts)


def rows() -> list:
    """One row per run folder with a shape record: the table's and the CSV's columns."""
    out = []
    for f in sorted(RUNS.glob("*/*/*/result.json")):
        r = json.loads(f.read_text())
        if "shape" not in r:
            continue
        sh, s, v = r["shape"], r.get("sim") or {}, r.get("vtr") or {}
        res, fm = (v.get("flow") or {}).get("resources") or {}, (v.get("flow") or {}).get("fmax_mhz")
        out.append(dict(variant=sh["variant"], block=sh["block"], size=sh["size"], dpe_size=f"{sh['R']}x{sh['C']}",
                        shape=" ".join(f"{k}{val}" for k, val in sh["shape"].items()), xbar=res.get("wc"), dsp=res.get("dsp_top"),
                        clb=res.get("clb"), mem=res.get("memory"), io=res.get("io"), device=(v.get("gates") or {}).get("device"),
                        tiles=v.get("tiles"), fmax_mhz=fm, cycles=s.get("cycles"),
                        us=(s.get("cycles") / fm if fm and s.get("cycles") else None),
                        cycles_source=s.get("source"), run_dir=str(f.parent.relative_to(ROOT)), note=v.get("provenance", ""),
                        ok=all(bool(x.get("ok")) for x in (s, v) if x)))      # the steps that have run
    return out


def table(a) -> int:
    rs = rows()
    cols = [c for c in CSV_COLS if c not in ("cycles_source", "run_dir", "note")] + ["ok"]
    fmt = lambda k, x: ("" if x is None else f"{x:.1f}" if k == "fmax_mhz" else f"{x:.2f}" if k == "us" else str(x))  # noqa: E731
    w = {k: max(len(k), *(len(fmt(k, r[k])) for r in rs)) if rs else len(k) for k in cols}
    print("  ".join(k.ljust(w[k]) for k in cols))
    for r in rs:
        print("  ".join(fmt(k, r[k]).ljust(w[k]) for k in cols))
    if a.json:
        Path(a.json).write_text(json.dumps(rs, indent=1) + "\n")
    if a.csv:
        cell = lambda k, x: ("" if x is None else f"{x:.3f}" if k == "fmax_mhz" else f"{x:.2f}" if k == "us" else x)  # noqa: E731
        with open(a.csv, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=CSV_COLS, extrasaction="ignore")
            wr.writeheader()
            for r in rs:
                wr.writerow({k: cell(k, r.get(k)) for k in CSV_COLS})
        print(f"csv: {a.csv} ({len(rs)} rows)")
    return 0


# ---- one, sweep ------------------------------------------------------------------------------------------------------------
def one(step: str, variant: str, block: str, shape: str, R: int, C: int, seed: int, util: tuple = vtr.ONE) -> int:
    blk = mapping.resolve(block, shape, R, C)
    ok = True
    for v in (mapping.VARIANTS if variant == "all" else [variant]):
        if blk["variants"][v]["status"] != "ready":              # a pending or n/a variant is reported, not a failure
            print(f"{v:<6} {blk['block']}_{blk['size']:<20} | {blk['variants'][v]['status']}", flush=True)
            continue
        if step in ("gen", "all"):
            ok &= bool(do_gen(v, blk, R, C).get("ok"))
        if step in ("sim", "all"):
            ok &= bool(do_sim(v, blk, R, C, seed).get("ok"))
        if step in ("vtr", "all"):
            ok &= bool(do_vtr(v, blk, R, C, seed, util).get("ok"))
        print(line(folder(v, R, C, blk)), flush=True)
    return 0 if ok else 1


def sweep(a) -> int:
    R, C = mapping.parse_dpe(a.dpe)
    variants = mapping.VARIANTS if a.variant == "all" else [a.variant]
    blocks = a.blocks.split(",") if a.blocks else list(mapping.HEAD_BLOCKS)
    shapes = mapping.shapes_arg(a.shapes)
    items = []
    for shape in shapes:
        for block in blocks:
            blk = mapping.resolve(block, shape, R, C)
            if block == "softmax" and shape not in mapping.SHAPE_NAMES:
                # a numeric head: its softmax is the standalone softmax (S, N, D), the form `softmax SxNxD` names
                sh = blk["shape"]
                shape_arg = f"{sh['S']}x{sh['N']}x{sh['D']}"
                blk = mapping.resolve(block, shape_arg, R, C)
                for v in variants:
                    if blk["variants"][v]["status"] == "ready" and (v, block, shape_arg, blk) not in items:
                        items.append((v, block, shape_arg, blk))
                continue
            for v in variants:
                if blk["variants"][v]["status"] == "ready":
                    items.append((v, block, shape, blk))
    print(f"sweep: {len(items)} ready (variant, block, shape) at {R}x{C}, step {a.step}, seed {a.seed}", flush=True)
    if a.step in ("gen", "sim", "all"):
        for v, block, shape, blk in items:
            do_gen(v, blk, R, C)
            if a.step != "gen":
                do_sim(v, blk, R, C, a.seed)
            print(line(folder(v, R, C, blk)), flush=True)
    if a.step in ("vtr", "all"):
        pending = [(folder(v, R, C, blk), [sys.executable, str(HERE / "run.py"), "vtr", v, block, shape, "--dpe", a.dpe,
                                           "--seed", str(a.seed), "--util", a.util]) for v, block, shape, blk in items]
        running, t0 = [], time.time()
        while pending or running:
            while pending and len(running) < a.jobs:
                d, cmd = pending.pop(0)
                d.mkdir(parents=True, exist_ok=True)
                log = open(d / "driver.log", "w")
                running.append((d, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT)), log))
                print(f"started  {d.parent.parent.name} {d.name}", flush=True)
            time.sleep(5)
            for item in list(running):
                d, proc, log = item
                if proc.poll() is not None:
                    log.close()
                    running.remove(item)
                    print(f"finished {line(d)}  [{(time.time() - t0) / 60:.1f} min]", flush=True)
        print(f"sweep done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


UTIL_HELP = ("the target utilizations of the VTR flow runs of one build, in order, e.g. none or 0.11 or "
             "none,0.5,0.25,0.11; each entry is one full flow run; default none: one run at VPR's own device size")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for step in STEPS:
        p = sub.add_parser(step, help=f"{step} one variant's block at one shape")
        p.add_argument("variant", choices=(*mapping.VARIANTS, "all"))
        p.add_argument("block")
        p.add_argument("shape")
        p.add_argument("--dpe", default="128x64")
        p.add_argument("--seed", type=int, default=mapping.SEED)
        p.add_argument("--util", default="none", help=UTIL_HELP)
    w = sub.add_parser("sweep", help="every ready (variant, block, shape); the VTR builds as parallel processes")
    w.add_argument("step", choices=STEPS)
    w.add_argument("--variant", choices=(*mapping.VARIANTS, "all"), default="all")
    w.add_argument("--blocks", help="comma-separated; default the head's five blocks")
    w.add_argument("--shapes", help="comma-separated head names or <n>x<d_model>x<d>, or the word sweep (exp.md); default the six")
    w.add_argument("--jobs", type=int, default=8)
    w.add_argument("--dpe", default="128x64")
    w.add_argument("--seed", type=int, default=mapping.SEED)
    w.add_argument("--util", default="none", help=UTIL_HELP)
    t = sub.add_parser("table", help="collect work/runs/*/*/*/result.json")
    t.add_argument("--json")
    t.add_argument("--csv", help="also write the rows as CSV, e.g. results/results.csv")
    a = ap.parse_args(argv)
    if a.cmd != "table":
        vtr.parse_util(a.util)                                  # a bad list stops the command before a run starts
    if a.cmd in STEPS:
        R, C = mapping.parse_dpe(a.dpe)
        return one(a.cmd, a.variant, a.block, a.shape, R, C, a.seed, vtr.parse_util(a.util))
    return sweep(a) if a.cmd == "sweep" else table(a)


if __name__ == "__main__":
    sys.exit(main())
