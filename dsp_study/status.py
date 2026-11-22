#!/usr/bin/env python3
"""status.py — the plan of the DSP study and its state. The default output is a summary: the crossbars and shapes, and
two tables (by crossbar, by n) of the runs required, the runs done, the syntheses and the caches. -v adds each point,
the cycle records and the folders.
Plan (exp.md D21, D22; PLAN below): the head with the output projection at d = 64, d_model 128 to 768 (6 values), one
VTR build at n = 2048 (BUILD_NS, D22) whose tiles and Fmax hold at each n of NS; crossbars 64x64, 128x64, 256x64, 512x64 (the R sweep at C = 64) and 512x64, 512x128,
512x256 (the C sweep at R = 512); the DSP-only head has no crossbar (the 128x64 tiling). Each of the three heads: a build at each d_model
(D23). A point = one head at one crossbar,
one d_model and one n of BUILD_NS with a build; a run = one seed (11, 13, 17; D17) of a point; a point is done when
its 3 runs are valid and of the current text. n sets the memories and the counters: two values of n share no netlist.
Seed: valid (a record, the flow passed, no check failed), failed (a record of a failed flow or check), running (a
process works on it), stopped (a folder, no record, no process), missing (no folder).
Text: the checksum of the lines of the generated top that are not comments or blank; current = equal to the top that
the generator writes today (the key in vtr.json). Folders (scripts/build.py): work/vtr_run/<impl>/<d_model>/<RxC>/<seed>,
DSP-only work/vtr_run/dsp/<d_model>/<seed>. Cache: <build>/cache/<stem>.blif with key.json, of the current text; the
seeds of a point share one netlist (exp.md D20). The script writes the tops of today to a scratch folder of work/tmp,
removes it, and changes nothing else.
  python3 dsp_study/status.py [-v] [--seeds] [--selftest]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

STUDY = Path(__file__).resolve().parent                         # dsp_study/
sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY / "scripts"))
import run  # noqa: E402  (scripts/run.py: the mapping, the generator, the run folders)

RUNS = STUDY / "work" / "runs"                                   # the records of the cycle models (result.json)
RUN = STUDY / "work" / "vtr_run"                                 # the VTR builds (scripts/build.py)
HEADROOM = 0.90                                                  # the busiest block type of a build: at most 90 % used
RULE = "busiest block type at most 90 % used (exp.md D15)"       # the sizing rule of every build; each record has it
ACCEPTED = {                                                     # a failed seed that the plan accepts
    ("hybrid", "512x128", 768, 13): "does not route; the Fmax of the point is the mean of seeds 11 and 17 "
                                    "(the user, 2026-11-18, exp.md D24)",
    ("dpe", "512x128", 576, 17): "does not route; the Fmax of the point is the mean of seeds 11, 13 and the extra "
                                 "seed 19 (the user, 2026-11-20, exp.md D27)",
}
IN_MEAN = {                                                      # an extra seed that the user puts in the mean of a point
    ("dpe", "512x128", 576): (19,),                              # exp.md D27 (the user, 2026-11-20)
}
D = 64                                                           # d_head
DMS = (128, 192, 256, 384, 576, 768)
R_SWEEP = ("64x64", "128x64", "256x64", "512x64")                # R at C = 64
C_SWEEP = ("512x64", "512x128", "512x256")                       # C at R = 512
SIZES = R_SWEEP + C_SWEEP[1:]
REF = "128x64"                                                   # the run-folder size of the DSP-only head
SEEDS = (11, 13, 17)
NS = (128, 256, 512, 1024, 2048)                                 # the sequence lengths of the sweep (cycles at each)
BUILD_NS = (2048,)                                               # the n of the VTR builds (D22): area and Fmax at each n
NAMES = dict(dsp="DSP-only", hybrid="Hybrid", dpe="DPE-based")
PLAN = dict(                                                     # the d_model values with a build (exp.md D21)
    dsp={REF: DMS},
    hybrid={s: DMS for s in SIZES},
    dpe={s: DMS for s in SIZES},                                 # D23: no estimate
)


def plan() -> list:
    """The (variant, size) rows of the plan: the DSP-only head one time, the two crossbar heads at each size."""
    return [("dsp", REF)] + [(v, s) for s in SIZES for v in ("hybrid", "dpe")]


def planned(variant: str, size: str) -> tuple:
    """The d_model values with a build for one row of the plan."""
    return PLAN[variant].get(size, ())


def coverage(variant: str) -> str:
    """The builds of one head in words: '<d_model values> at <sizes>', one group for each set of d_model values."""
    if variant == "dsp":
        return "d_model " + ", ".join(map(str, planned("dsp", REF)))
    by = {}
    for s in SIZES:
        if planned(variant, s):
            by.setdefault(planned(variant, s), []).append(s)
    return "; ".join(f"{', '.join(map(str, d))} at {', '.join(ss)}" for d, ss in by.items())


def shape_name(n: int, dm: int, d: int) -> str:
    """The name of a head shape in the run folders: a named head of dse/space.py, or <n>x<d_model>x<d>."""
    for name in sorted(run.mapping.SHAPE_NAMES):
        h = run.mapping.HEADS[name]
        if (h["n"], h["d_model"], h["d"]) == (n, dm, d):
            return name
    return f"{n}x{dm}x{d}"


def build_dir(variant: str, size: str, dm: int, root: Path | None = None) -> Path:
    """The folder of one build: <root>/<impl>/<d_model>/<RxC>; the DSP-only head has no crossbar: <root>/dsp/<d_model>."""
    base = (root or RUN) / variant / str(dm)
    return base if variant == "dsp" else base / size


def seed_dir(variant: str, size: str, dm: int, seed: int, root: Path | None = None) -> Path:
    return build_dir(variant, size, dm, root) / str(seed)


def cache_of(bd: Path, key: dict) -> dict | None:
    """The synthesis cache of a build when its key is `key`: blif (the netlist after ABC) and gates (of the synthesis)."""
    f = bd / "cache" / "key.json"
    if not f.is_file():
        return None
    c = json.loads(f.read_text())
    blif = bd / "cache" / c["blif"]
    return dict(blif=blif, gates=c["gates"]) if c["key"] == key and blif.is_file() else None


def key_text(path: Path) -> str | None:
    """The checksum of the lines of a Verilog file that are not comments or blank (synthesis reads no comment and no
    indentation), or None when there is no file."""
    if not path.is_file():
        return None
    lines = (line.strip() for line in path.read_text(errors="replace").splitlines())
    return hashlib.md5("\n".join(x for x in lines if x and not x.startswith("//")).encode()).hexdigest()


def processes() -> list:
    """(working folder, words of the command line) of each process of this machine, from /proc."""
    out = []
    for p in Path("/proc").glob("[0-9]*"):
        try:
            cwd = os.readlink(p / "cwd")
            cmd = [c.decode(errors="replace") for c in (p / "cmdline").read_bytes().split(b"\0") if c]
        except OSError:
            continue
        out.append((cwd, cmd))
    return out


def building(procs: list, folder: Path, variant: str, size: str, dm: int) -> bool:
    """True when a process works in the seed folder, or a build.py process builds this build (it runs its seeds in
    order: a seed with no record is next)."""
    f = str(folder)
    want = ["run", variant, str(dm)] + ([] if variant == "dsp" else [size])
    for cwd, cmd in procs:
        if cwd == f or cwd.startswith(f + os.sep):
            return True
        if any(c.endswith("build.py") for c in cmd):
            i = next((k for k, c in enumerate(cmd) if c.endswith("build.py")), 0)
            if cmd[i + 1:i + 1 + len(want)] == want and "--dry" not in cmd:
                return True
    return False


def seed_state(folder: Path, is_running: bool) -> tuple:
    """(state, record or None) of one seed folder: valid, failed, running, stopped or missing (see the docstring).
    The rule: valid = the flow passed and no check failed."""
    if not folder.is_dir():
        return "missing", None
    f = folder / "vtr.json"
    if not f.is_file():
        return ("running" if is_running else "stopped"), None
    try:
        v = json.loads(f.read_text())
    except (OSError, ValueError):
        return "failed", None
    bad = [k for k, ok in (v.get("checks") or {}).items() if not ok]
    if not v.get("ok") and not bad:
        bad = ["failed"]
    return ("valid" if (v.get("flow") or {}).get("rc") == 0 and not bad else "failed"), v


def current(variant: str, size: str, dm: int, tmp: Path, n: int = NS[0], d: int = D) -> dict:
    """The top that the generator writes today for one point: map ('ready', or why the mapping stops the point), key
    (key_text of the top, None when the mapping stops it) and name (the shape name of the run folder)."""
    R, C = (int(x) for x in size.split("x"))
    out = dict(map="ready", key=None, name=shape_name(n, dm, d))
    try:
        blk = run.mapping.resolve("attention_o", out["name"], R, C)
        v = blk["variants"][variant]
    except Exception as e:                                       # noqa: BLE001 (a check of the mapping stops the point)
        out["map"] = f"the mapping stops: {e}"
        return out
    if v.get("status") != "ready":
        out["map"] = str(v.get("status"))
        return out
    keep, run.gen.GEN = run.gen.GEN, tmp
    try:
        e = run.gen.emit(variant, blk["block"], blk["size"], blk["point"], R, C, v["params"])
    finally:
        run.gen.GEN = keep
    out["key"] = key_text(Path(e["path"]))
    return out


def point(variant: str, size: str, dm: int, procs: list, tmp: Path, n: int = BUILD_NS[0], d: int = D,
          cur: dict | None = None, runs: Path | None = None) -> dict:
    """The state of one point: its seeds (state, text, Fmax, folder), the count of done seeds and the cache. A point at
    an n or a d that the plan does not build has no folder (DSE stage 1 asks for its own shapes)."""
    cur = cur or current(variant, size, dm, tmp, n, d)
    name = cur["name"]
    built = n in BUILD_NS and d == D
    bd = build_dir(variant, size, dm, runs)
    seeds = {}
    alive = built and building(procs, bd, variant, size, dm)
    for s in SEEDS:
        f = seed_dir(variant, size, dm, s, runs) if built else (runs or RUN) / "none" / str(s)
        state, rec = seed_state(f, alive)
        if alive and rec is None and not any(x["state"] == "running" for x in seeds.values()):
            state = "running"                      # the seed that the build works on now (its synthesis or its VPR)
        elif state == "running":
            state = "missing"                      # a later seed of a build that runs: its turn comes
        key = ((rec or {}).get("key") or {}).get("top")
        same = key == cur["key"] and (rec or {}).get("rule") == RULE      # the text and the sizing rule
        text = None if key is None else ("unknown" if cur["key"] is None else ("current" if same else "older"))
        fmax = ((rec or {}).get("flow") or {}).get("fmax_mhz") if state == "valid" else None
        if state == "failed" and text == "current" and (variant, size, dm, s) in ACCEPTED:
            state = "accepted"                     # a failure that the plan accepts: the point needs no more runs
        seeds[s] = dict(state=state, text=text, fmax=fmax, folder=f)
    c = json.loads((bd / "cache" / "key.json").read_text()) if built and (bd / "cache" / "key.json").is_file() else None
    cache = bd / "cache" / c["blif"] if c and cur["key"] is not None and c["key"]["top"] == cur["key"] \
        and (bd / "cache" / c["blif"]).is_file() else None
    done = sum(1 for x in seeds.values() if x["state"] in ("valid", "accepted") and x["text"] == "current")
    killed = len(list(bd.glob("*.killed-*"))) if built else 0      # the folders of the runs that did not end
    return dict(variant=variant, size=size, d_model=dm, n=n, d=d, name=name, map=cur["map"], seeds=seeds, done=done,
                cache=cache, killed=killed)


def cell(p: dict) -> str:
    """The table cell of one point: done seeds/3 and the flags of the legend (main)."""
    if p["map"] != "ready":
        return "map!"
    st = [x["state"] for x in p["seeds"].values()]
    tx = [x["text"] for x in p["seeds"].values()]
    if all(s == "missing" for s in st) and p["cache"] is None:
        return "-"
    flags = ("c" if p["cache"] else "") + ("r" if "running" in st else "") + ("k" if p.get("killed") else "") \
        + ("x" if "failed" in st or "stopped" in st else "") + ("o" if "older" in tx else "")
    return f"{p['done']}/3" + (f" {flags}" if flags else "")


def cycles(size: str, dm: int, runs: Path | None = None) -> int:
    """How many of the 5 sequence lengths (NS) have a record of the legacy simulator for the DPE-based head."""
    k = 0
    for n in NS:
        f = (runs or RUNS) / "dpe" / size / f"attention_o_{shape_name(n, dm, D)}" / "result.json"
        try:
            sim = json.loads(f.read_text()).get("sim") or {}
        except (OSError, ValueError):
            continue
        k += bool(sim.get("ok") and sim.get("cycles"))
    return k


def size_of(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for top, _, files in os.walk(path):
        for x in files:
            try:
                total += os.lstat(os.path.join(top, x)).st_size
            except OSError:
                pass
    return total


def other_folders(plan_folders: set, runs: Path | None = None, work: Path | None = None) -> list:
    """(kind, folders, bytes) of the run folders of work/runs by kind, then the archive and the scratch folders."""
    runs, work = runs or RUNS, work or STUDY / "work"
    kinds = {}
    for sub in sorted(p for p in runs.glob("*/*") if p.is_dir()):        # <variant>/<size>
        for f in sorted(p for p in sub.iterdir() if p.is_dir()):
            if f in plan_folders:
                kind = "old builds (attention_o, the layout before work/vtr_run)"
            elif {x.name for x in f.iterdir()} <= {"result.json"}:
                kind = "records only (result.json: cycles and simulations)"
            else:
                kind = "other builds (heads with no output projection, blocks)"
            k = kinds.setdefault(kind, [0, 0])
            k[0] += 1
            k[1] += size_of(f)
    out = [(kind, c, b) for kind, (c, b) in kinds.items()]
    if (work / "vtr_run").is_dir():
        out.insert(0, ("work/vtr_run (the builds of the plan)", sum(1 for _ in (work / "vtr_run").glob("*/*")),
                       size_of(work / "vtr_run")))
    old = work / "archive" / "seed11_older_text"
    if old.is_dir():
        out.append(("work/archive/seed11_older_text (old seed-11 builds, unused)", sum(1 for _ in old.glob("*/*/*/*")),
                    size_of(old)))
    arch = [x for x in (work / "archive").glob("*") if x.is_dir() and x != old] if (work / "archive").is_dir() else []
    if arch:
        out.append(("work/archive, other (snapshots of older sources)", len(arch), sum(size_of(x) for x in arch)))
    for name, kind in (("tmp", "work/tmp (scratch)"), ("tb", "work/tb (simulation scratch)")):
        f = work / name
        if f.is_dir():
            out.append((kind, sum(1 for x in f.iterdir() if x.is_dir()), size_of(f)))
    return out


def reason(why: str) -> str:
    """The reason of a stop of the mapping without the name of the point ("... head <name> at <RxC>: <reason>")."""
    return why.split(": ")[-1]


def gib(b: int) -> str:
    return f"{b / 2**30:.1f} GiB"


def summary(pts: list, by: str = "crossbar") -> list:
    """The rows of a summary table: one for each crossbar ('none' = the DSP-only head; by = "crossbar") or for each n
    (by = "n"), then 'total'. Each row: points; runs (points x seeds); done (the valid runs of the current text); todo
    (runs - done); caches (the points with a cache); dms (the d_model values at which each point of the row is done);
    stop (the points that the mapping stops); running, failed (failed or stopped) and older (of an older text) runs; syn
    (the syntheses to do: the points that are not done and have no cache); reuse (the runs to do that take the netlist
    of their point: todo - syn)."""
    keys = ("none",) + SIZES if by == "crossbar" else BUILD_NS
    group = (lambda p: "none" if p["variant"] == "dsp" else p["size"]) if by == "crossbar" else (lambda p: p["n"])
    out = []
    for key in keys + ("total",):
        ps = [p for p in pts if key == "total" or group(p) == key]
        runs = [x for p in ps for x in p["seeds"].values()]
        done = sum(p["done"] for p in ps)
        todo = len(ps) * len(SEEDS) - done
        syn = sum(1 for p in ps if p["done"] < len(SEEDS) and not p["cache"])
        out.append(dict(
            key=key, points=len(ps), runs=len(ps) * len(SEEDS), done=done, todo=todo, syn=syn, reuse=todo - syn,
            caches=sum(1 for p in ps if p["cache"]),
            dms=[dm for dm in DMS if any(p["d_model"] == dm for p in ps)
                 and all(p["done"] == len(SEEDS) for p in ps if p["d_model"] == dm)],
            stop=sum(1 for p in ps if p["map"] != "ready"),
            running=sum(1 for x in runs if x["state"] == "running"),
            failed=sum(1 for x in runs if x["state"] in ("failed", "stopped")),
            older=sum(1 for x in runs if x["text"] == "older")))
    return out


def table(cols: list, rows: list) -> str:
    """A text table: cols = (title, '<' or '>') for each column; rows = lists of cells, None = a rule line."""
    w = [max([len(t)] + [len(str(r[i])) for r in rows if r is not None]) for i, (t, _) in enumerate(cols)]
    line = lambda cells: "  ".join(f"{str(c):{a}{w[i]}}" for i, (c, (_, a)) in enumerate(zip(cells, cols)))  # noqa: E731
    rule = "-" * (sum(w) + 2 * (len(w) - 1))
    return "\n".join([line([t for t, _ in cols]), rule] + [rule if r is None else line(r) for r in rows])


def count_table(rows: list, title: str, label) -> str:
    cols = [(title, "<"), ("points", ">"), ("runs", ">"), ("done", ">"), ("to do", ">"), ("syntheses", ">"),
            ("reuse", ">"), ("caches", ">"), ("stopped", ">")]
    cells = [[label(x["key"]), x["points"], x["runs"], x["done"], x["todo"], x["syn"], x["reuse"], x["caches"],
              x["stop"] or ""] for x in rows]
    return table(cols, cells[:-1] + [None] + cells[-1:])


def show_summary(pts: list, records: int | None = None) -> None:
    """records: the count of (crossbar, d_model) pairs with the DPE-based cycle records of all NS (None: not shown)."""
    print(f"DSP study (exp.md D21 to D23): the head with the output projection, d_head = {D}, VTR builds at "
          f"n = {', '.join(map(str, BUILD_NS))}; seeds {', '.join(map(str, SEEDS))}")
    print(f"  crossbars: R sweep {' -> '.join(R_SWEEP)}; C sweep {' -> '.join(C_SWEEP)}")
    print(f"  shapes:    d_model = {', '.join(map(str, DMS))}; n = {', '.join(map(str, NS))} (cycles at each n; tiles "
          f"and Fmax of the build)")
    print(f"  builds:    DSP-only (no crossbar): {coverage('dsp')}\n"
          f"             Hybrid: {coverage('hybrid')}\n             DPE-based: {coverage('dpe')}\n")
    print(count_table(summary(pts), "crossbar", lambda k: "none (DSP-only)" if k == "none" else k))
    if len(BUILD_NS) > 1:
        print("\n" + count_table(summary(pts, "n"), "n", str))
    t = summary(pts)[-1]
    print("\npoints: one head at one crossbar, one d_model and one n. runs: 3 seeds of each point. done: valid runs of "
          "the current text.\nsyntheses: the points to do with no cache, one synthesis each (D20). reuse: the runs to "
          "do that take the netlist of\ntheir point (VPR only). caches: the points with a netlist of the current text. "
          "Two values of n share no netlist.")
    print(f"To do: {t['syn']} syntheses and {t['todo']} VPR runs; {t['reuse']} of the VPR runs reuse a netlist.")
    pairs = len(SIZES) * len(DMS)
    est = pairs - sum(len(planned("dpe", s)) for s in SIZES)
    if est:
        print(f"DPE-based estimates: {est} of {pairs} (crossbar, d_model) pairs have no build: tiles and Fmax from the "
              "builds of the crossbar,\ncycles from the legacy simulator"
              + (f" (records of n = {NS[0]} to {NS[-1]} at {records} of {pairs} pairs)." if records is not None else "."))
    for why in sorted({reason(p["map"]) for p in pts if p["map"] != "ready"}):
        where = sorted({p["size"] for p in pts if p["map"] != "ready" and reason(p["map"]) == why}, key=SIZES.index)
        print(f"The mapping stops the points at {', '.join(where)}: {why[:120]}.")
    nk = sum(p.get("killed", 0) for p in pts)
    if nk:
        print(f"{nk} runs did not end (folders *.killed-*): start their builds again to resume (scripts/build.py).")
    for k, what in (("running", "runs work now"), ("failed", "runs failed or stopped (to do again)"),
                    ("older", "runs are of an older text (to do again)")):
        if t[k]:
            print(f"{t[k]} {what}.")
    print("Each point, the cycle records and the folders: python3 dsp_study/status.py -v")


def details(pts: list, by: dict) -> None:
    print("\n\nEach point. cell: done seeds/3 (valid and of the current text); c = a cache (a netlist after synthesis "
          "of the current text);\n      r = a seed runs; x = a seed failed or stopped; o = a build of an older text; "
          "- = no build yet; k = a run did not end (a folder *.killed-*); map! = the mapping stops the point;\n      est = no build in the plan (an estimate)\n")
    head = f"{'head':<10} {'crossbar':<9} {'n':>5}" + "".join(f"{f'd={dm}':>10}" for dm in DMS)
    print(head)
    print("-" * len(head))
    for v, s in plan():
        for n in BUILD_NS:
            print(f"{NAMES[v]:<10} {('none' if v == 'dsp' else s):<9} {n:>5}"
                  + "".join(f"{cell(by[(v, s, dm, n)]) if (v, s, dm, n) in by else 'est':>10}" for dm in DMS))
    stop = [p for p in pts if p["map"] != "ready"]
    for why in sorted({reason(p["map"]) for p in stop}):
        hit = [p for p in stop if reason(p["map"]) == why]
        where = sorted({f"{NAMES[p['variant']]} {p['size']}" for p in hit})
        print(f"  map! at {', '.join(where)} ({len(hit)} points): {why[:150]}")

    print(f"\nDPE-based cycle records (legacy simulator), records of {len(NS)} sequence lengths (n = 128 to 2048):")
    print(f"  {'crossbar':<9}" + "".join(f"{f'd={dm}':>8}" for dm in DMS))
    for s in SIZES:
        print(f"  {s:<9}" + "".join(f"{f'{cycles(s, dm)}/{len(NS)}':>8}" for dm in DMS))

    print(f"\nBuild folders: {RUN}/<impl>/<d_model>/<RxC>/<seed> (DSP-only: dsp/<d_model>/<seed>)")
    print("Run folders and scratch folders:")
    for kind, count, b in other_folders(set()):
        print(f"  {kind:<60} {count:>4} folders {gib(b):>10}")


def seeds(pts: list) -> None:
    print("\nSeeds (state, text, Fmax MHz):")
    for p in pts:
        if all(x["state"] == "missing" for x in p["seeds"].values()):
            continue
        parts = [f"s{s} {x['state']}" + (f" {x['text']}" if x["text"] else "") + (f" {x['fmax']:.3f}" if x["fmax"] else "")
                 for s, x in p["seeds"].items()]
        print(f"  {NAMES[p['variant']]:<9} {p['size']:<8} n={p['n']:<5} d={p['d_model']:<4} " + "; ".join(parts)
              + (f"; cache {p['cache'].relative_to(STUDY)}" if p["cache"] else ""))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-v", "--verbose", action="store_true", help="add each point, the cycle records and the folders")
    ap.add_argument("--seeds", action="store_true", help="add one line for each seed of each point")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    procs = processes()
    scratch = STUDY / "work" / "tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="status_") as t:
        pts = [point(v, s, dm, procs, Path(t), n=n) for v, s in plan() for dm in planned(v, s) for n in BUILD_NS]
    show_summary(pts, sum(1 for s in SIZES for dm in DMS if cycles(s, dm) == len(NS)))
    if a.verbose:
        details(pts, {(p["variant"], p["size"], p["d_model"], p["n"]): p for p in pts})
    if a.seeds:
        seeds(pts)
    return 0


def selftest() -> int:
    """The functions of the state on made folders: the checksum, the seed states, the process match, the point and its
    cell, the cycle records and the kinds of folders."""
    global RUNS
    keep = RUNS
    base = STUDY / "work" / "tmp"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base, prefix="status_selftest_") as t:
        t = Path(t)
        RUNS = t / "runs"
        try:
            v1, v2, v3 = (t / f"v{k}.v" for k in (1, 2, 3))
            v1.write_text("// head 1\n// sources a\n\nmodule m(input a, output y);\n  assign y = a; // x\nendmodule\n")
            v2.write_text("// another head, other day\nmodule m(input a, output y);\n    assign y = a; // x\n\nendmodule\n")
            v3.write_text("// head 1\nmodule m(input a, output y);\n  assign y = ~a; // x\nendmodule\n")
            assert key_text(v1) == key_text(v2), "comments, blank lines and indentation must not count"
            assert key_text(v1) != key_text(v3), "a change of the logic must count"
            assert key_text(t / "none.v") is None
            (t / "e1.v").write_text("")
            (t / "e2.v").write_text("// only a comment\n\n")
            assert key_text(t / "e1.v") == key_text(t / "e2.v") != key_text(v1)

            R = t / "vtr_run"
            assert build_dir("dpe", "128x64", 128, R) == R / "dpe" / "128" / "128x64"
            assert seed_dir("dsp", "128x64", 768, 13, R) == R / "dsp" / "768" / "13"     # no crossbar level
            f = seed_dir("dpe", "128x64", 128, 11, R)
            assert seed_state(f, False) == ("missing", None)
            f.mkdir(parents=True)
            assert seed_state(f, False)[0] == "stopped" and seed_state(f, True)[0] == "running"
            ok = dict(ok=True, checks=dict(flow=True, crossbars=True), flow=dict(rc=0, fmax_mhz=100.0))
            for rec, want in ((ok, "valid"), (dict(ok, flow=dict(rc=1, fmax_mhz=90.0)), "failed"),
                              (dict(ok, checks=dict(flow=True, crossbars=False)), "failed")):
                (f / "vtr.json").write_text(json.dumps(rec))
                assert seed_state(f, False)[0] == want, (rec, want)

            cmd = ["python3", "/x/build.py", "run", "dpe", "128", "128x64", "--root", str(R)]
            assert building([(str(f), [])], f, "dpe", "128x64", 128)                         # works in the folder
            assert building([(str(t), cmd)], f, "dpe", "128x64", 128)                        # the build process
            assert not building([(str(t), cmd)], f, "dpe", "512x128", 128)                   # another crossbar
            assert not building([(str(t), cmd + ["--dry"])], f, "dpe", "128x64", 128)       # a dry run builds nothing

            cur = dict(map="ready", key=key_text(v1), name="2048x128x64")
            bd = build_dir("dpe", "128x64", 128, R)
            for s, src in ((11, v1), (13, v1), (17, v3)):
                (seed_dir("dpe", "128x64", 128, s, R)).mkdir(parents=True, exist_ok=True)
                (seed_dir("dpe", "128x64", 128, s, R) / "vtr.json").write_text(json.dumps(dict(ok, key=dict(top=key_text(src)), rule=RULE)))
            (bd / "cache").mkdir()
            (bd / "cache" / "x.blif").write_text(".model x\n.end\n")
            (bd / "cache" / "key.json").write_text(json.dumps(dict(key=dict(top=key_text(v1), arch="a"), seed=11, blif="x.blif", gates={})))
            p = point("dpe", "128x64", 128, [], t, cur=cur, runs=R)
            assert p["done"] == 2 and p["seeds"][17]["text"] == "older" and p["cache"].name == "x.blif", p
            assert cell(p) == "2/3 co", cell(p)
            assert cache_of(bd, dict(top=key_text(v1), arch="a"))["blif"].name == "x.blif" and cache_of(bd, dict(top="z", arch="a")) is None
            assert point("dpe", "128x64", 128, [], t, n=128, cur=cur, runs=R)["done"] == 0, "an n with no build"
            (seed_dir("dpe", "128x64", 128, 13, R) / "vtr.json").write_text(json.dumps(dict(ok, key=dict(top=key_text(v1)))))
            assert point("dpe", "128x64", 128, [], t, cur=cur, runs=R)["seeds"][13]["text"] == "older", "a record of no rule"
            assert cell(point("dpe", "512x64", 128, [], t, cur=dict(cur), runs=R)) == "-"

            for n, sim in ((128, dict(ok=True, cycles=4500)), (256, dict(ok=False, cycles=9000)), (512, dict(ok=True, cycles=0))):
                g = RUNS / "dpe" / "128x64" / f"attention_o_{shape_name(n, 128, D)}"
                g.mkdir(parents=True, exist_ok=True)
                (g / "result.json").write_text(json.dumps(dict(sim=sim)))
            assert cycles("128x64", 128) == 1 and cycles("512x64", 128) == 0
            assert reason("the mapping stops: head bert_tiny at 512x256: B_kv a multiple of Q = 32 (x)") == \
                "B_kv a multiple of Q = 32 (x)" and reason("outside the domain") == "outside the domain"

            def made(variant, size, dm, states, text="current", cache=False, stop=False):
                sd = {s: dict(state=st, text=None if st == "missing" else text) for s, st in zip(SEEDS, states)}
                done = sum(1 for x in sd.values() if x["state"] == "valid" and x["text"] == "current")
                return dict(variant=variant, size=size, d_model=dm, n=128, seeds=sd, done=done,
                            cache=Path("n") if cache else None, map="the mapping stops: x" if stop else "ready")
            empty = summary([])
            assert [r["key"] for r in empty] == ["none", *SIZES, "total"]
            assert all(r["points"] == r["runs"] == r["done"] == r["todo"] == r["syn"] == 0 and r["dms"] == [] for r in empty)
            V = ("valid",) * 3
            pts = [made("dsp", REF, 128, V, cache=True),                          # the DSP-only head: crossbar 'none'
                   made("hybrid", "128x64", 128, V, cache=True), made("dpe", "128x64", 128, V, cache=True),
                   made("hybrid", "128x64", 192, V, cache=True),                   # one of the two heads done at 192
                   made("dpe", "128x64", 192, ("valid", "running", "missing"), cache=True),
                   made("hybrid", "512x64", 256, ("valid", "failed", "stopped")),  # no cache: one synthesis to do
                   made("dpe", "512x64", 256, V, text="older"),                    # valid runs of an older text: not done
                   made("hybrid", "512x256", 768, ("missing",) * 3, stop=True)]
            r = {x["key"]: x for x in summary(pts)}
            assert (r["none"]["points"], r["none"]["runs"], r["none"]["done"], r["none"]["dms"]) == (1, 3, 3, [128])
            assert r["128x64"]["points"] == 4 and r["128x64"]["done"] == 10 and r["128x64"]["todo"] == 2
            assert r["128x64"]["dms"] == [128], "192 is not done: the DPE-based head has 1 of 3 runs"
            assert r["128x64"]["caches"] == 4 and r["128x64"]["syn"] == 0 and r["128x64"]["running"] == 1
            assert r["512x64"]["done"] == 1 and r["512x64"]["failed"] == 2 and r["512x64"]["older"] == 3
            assert r["512x64"]["syn"] == 2 and r["512x64"]["dms"] == [], "the older text and the failed runs are to do"
            assert r["512x256"]["stop"] == 1 and r["512x256"]["todo"] == 3 and r["512x256"]["dms"] == []
            assert r["256x64"]["points"] == 0 and r["256x64"]["dms"] == [], "no point: no d_model is done"
            t_ = r["total"]
            assert (t_["points"], t_["runs"], t_["done"], t_["caches"], t_["stop"]) == (8, 24, 14, 5, 1)
            assert t_["todo"] == t_["runs"] - t_["done"] == sum(r[k]["todo"] for k in ("none", *SIZES))
            assert t_["syn"] == 3 and t_["running"] == 1 and t_["failed"] == 2 and t_["older"] == 3 and t_["reuse"] == 7
            assert [x["key"] for x in summary(pts, "n")] == [*BUILD_NS, "total"]

            assert set(SIZES) == set(R_SWEEP) | set(C_SWEEP) and len(SIZES) == len(set(SIZES))
            assert all(planned("hybrid", s) == DMS for s in SIZES) and planned("dsp", REF) == DMS
            assert planned("dsp", "512x128") == () and planned("dpe", "1024x64") == ()
            assert all(planned("dpe", s) == DMS for s in SIZES), "D23: each d_model at each crossbar"
            assert all(set(planned(v, s)) <= set(DMS) for v in PLAN for s in PLAN[v])
            keep_plan = PLAN["dpe"]
            try:
                PLAN["dpe"] = {"128x64": (128, 768), "64x64": (128, 768), "512x128": (128, 192, 768)}
                assert coverage("dpe") == "128, 768 at 64x64, 128x64; 128, 192, 768 at 512x128", coverage("dpe")
                PLAN["dpe"] = {}
                assert coverage("dpe") == ""
            finally:
                PLAN["dpe"] = keep_plan
        finally:
            RUNS = keep
    print("selftest ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
