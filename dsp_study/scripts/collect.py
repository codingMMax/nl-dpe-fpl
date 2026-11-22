#!/usr/bin/env python3
"""collect.py — the 78 points of the sweep (exp.md section 3), one row each, from the records of the VTR builds at
n = 2048 (work/vtr_run/.../<seed>/vtr.json, scripts/build.py; status.py finds the state of each seed).
A seed is in the mean when its record is valid (the flow passed, no check failed) and of the current text and rule.
The Fmax of a point is the mean of those seeds (exp.md D17). A failed seed that the plan accepts (status.ACCEPTED:
D24, D27) is not in the mean. An extra seed (a folder that is not 11, 13 or 17) is not in the mean either; the column
`extra` gives its Fmax. The exception: an extra seed that status.IN_MEAN names for its point (D27) is in the mean; it
must have a valid record of the same text, rule and VPR options as the plan seeds, or the script stops. The counts, the tiles and the device of the seeds of a point must be equal, the tiles
must be CLB + A x crossbars + 4 DSP + 2 mem (exp.md section 4), and the crossbar and DSP counts must be those of the
mapping. If not, the script stops. A point whose seeds are not all done has a note (running, no record, older text).
It reads the records and writes the CSV only; the tops of today go to a scratch folder of work/tmp (status.py).

  collect.py [--csv dsp_study/results/attention_o_n2048.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent      # dsp_study/
sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY))
sys.path.insert(0, str(STUDY / "scripts"))
import status  # noqa: E402

N = status.BUILD_NS[0]                               # the n of the builds (D22)
CELLS = {"64x64": 6, "128x64": 6, "256x64": 10, "512x64": 18, "512x128": 18, "512x256": 36}   # A (exp.md section 4)
NO_XBAR = "none"                                     # the crossbar column of the DSP-only head
COLS = ["head", "dpe_size", "n", "d_model", "d", "seeds", "done", "valid", "accepted", "extra", "failed_gates", "note",
        "xbar", "xbar_expected", "dsp", "dsp_expected", "clb", "mem", "io", "device", "busiest", "busiest_util",
        "tiles", "fmax_mhz", "fmax_seed_mhz", "fmax_min_mhz", "fmax_max_mhz", "vpr_gib", "vpr_h", "build_dir"]


def counts(rec: dict) -> tuple:
    """What must be equal for all seeds of a point: the block counts, the tiles and the device."""
    res = (rec.get("flow") or {}).get("resources") or {}
    return (res.get("wc", 0), res.get("dsp_top", 0), res.get("clb"), res.get("memory", 0), res.get("io"),
            rec.get("tiles"), (rec.get("device_use") or {}).get("device"))


def tiles_of(size: str, xbar: int, dsp: int, clb: int, mem: int) -> int:
    """tiles = CLB + A x crossbars + 4 DSP + 2 mem (exp.md section 4); A = 0 for the DSP-only head."""
    return clb + (CELLS[size] if size != NO_XBAR else 0) * xbar + 4 * dsp + 2 * mem


def why(rec: dict) -> list:
    """The names of the checks that failed in one record (the flow first)."""
    bad = [k for k, ok in (rec.get("checks") or {}).items() if not ok]
    return bad or ([] if rec.get("ok") else ["failed"])


def merge(variant: str, size: str, dm: int, seeds: dict, extra: dict, in_mean: tuple | None = None) -> dict:
    """The values of one point. seeds: plan seed -> dict(state, text, rec) (status.point: valid, failed, accepted,
    running, stopped, missing; text current, older, unknown or None); extra: seed -> record or None for a folder
    with no record; in_mean: the extra seeds in the mean (default: status.IN_MEAN of the point).
    Stops (SystemExit) when the seeds of the current text do not agree or break a gate."""
    name = f"{status.NAMES[variant]} {size} d_model {dm}"
    cur = {s: x for s, x in seeds.items() if x["rec"] is not None and x["text"] == "current"}
    mean = [s for s, x in cur.items() if x["state"] == "valid"]
    named = status.IN_MEAN.get((variant, size, dm), ()) if in_mean is None else in_mean
    ref = next((x["rec"] for x in cur.values()), None)                 # a plan seed of the current text
    for s in named:
        r = extra.get(s)
        same = ref is not None and r is not None and all(r.get(k) == ref.get(k) for k in ("key", "rule", "vpr_args"))
        bad = ("a seed of the plan" if s in seeds else "no record" if r is None
               else "another text, rule or VPR option" if not same
               else "a failed record" if why(r) or (r.get("flow") or {}).get("rc") != 0 else None)
        if bad:
            raise SystemExit(f"{name}: the extra seed {s} that status.IN_MEAN puts in the mean is {bad}")
        cur[s] = dict(state="valid", text="current", rec=r)
        mean.append(s)
    notes, failed = [], []
    for s, x in seeds.items():
        if x["rec"] is not None and x["state"] in ("failed", "accepted"):
            failed.append(f"seed {s}: {' '.join(why(x['rec']))}")
        if x["state"] == "accepted":
            notes.append(f"seed {s}: {status.ACCEPTED[(variant, size, dm, s)]}")
        elif x["state"] == "failed" and x["text"] == "current":
            notes.append(f"seed {s}: failed, not in the mean")
        elif x["rec"] is not None and x["text"] != "current":
            notes.append(f"seed {s}: a record of an older text or rule, not in the mean")
        elif x["state"] in ("running", "stopped", "missing"):
            notes.append(f"seed {s}: {dict(running='the build runs', stopped='a run that did not end', missing='no run yet')[x['state']]}")
    ext = []
    for s, rec in sorted(extra.items()):
        if s in named:                                                  # in the mean: the column seeds has it
            continue
        if rec is None:
            ext.append(f"{s}: no record")
        elif rec.get("key") != (cur[mean[0]]["rec"].get("key") if mean else rec.get("key")):
            ext.append(f"{s}: another text")
        elif not why(rec) and (rec.get("flow") or {}).get("rc") == 0:
            ext.append(f"{s}: {rec['flow']['fmax_mhz']:.3f} MHz")
        else:
            ext.append(f"{s}: failed ({' '.join(why(rec))})")
    out = dict(head=status.NAMES[variant], dpe_size=size, n=N, d_model=dm, d=status.D, done=sum(
        1 for x in seeds.values() if x["state"] in ("valid", "accepted") and x["text"] == "current"),
        accepted=" ".join(str(s) for s, x in seeds.items() if x["state"] == "accepted"), extra="; ".join(ext),
        failed_gates="; ".join(failed), note="; ".join(notes))
    if not cur:
        return dict(out, seeds="", valid=False)
    first = next(iter(cur))
    c0 = counts(cur[first]["rec"])
    diff = [s for s, x in cur.items() if counts(x["rec"]) != c0]
    if diff:
        raise SystemExit(f"{name}: the counts of seeds {diff} are not those of seed {first}: "
                         f"{ {s: counts(x['rec']) for s, x in cur.items()} }")
    xbar, dsp, clb, mem, io, tiles, device = c0
    if tiles != tiles_of(size, xbar, dsp, clb, mem):
        raise SystemExit(f"{name}: tiles {tiles} in the record, the formula gives {tiles_of(size, xbar, dsp, clb, mem)}")
    exp = cur[first]["rec"].get("expected") or {}
    if (xbar, dsp) != (exp.get("dpe"), exp.get("dsp")):
        raise SystemExit(f"{name}: {xbar} crossbars and {dsp} DSPs, the mapping expects {exp}")
    f = [cur[s]["rec"]["flow"]["fmax_mhz"] for s in mean]
    for s, v in zip(mean, f):
        if not (isinstance(v, (int, float)) and 0 < v < float("inf")):       # also refuses NaN
            raise SystemExit(f"{name}: seed {s} is valid with the Fmax {v}")
    use = cur[first]["rec"].get("device_use") or {}
    flows = [cur[s]["rec"].get("flow") or {} for s in mean]
    return dict(out, seeds=" ".join(map(str, mean)), valid=bool(mean), xbar=xbar, xbar_expected=exp.get("dpe"),
                dsp=dsp, dsp_expected=exp.get("dsp"), clb=clb, mem=mem, io=io, device=device,
                busiest=use.get("busiest"), busiest_util=round(use["busiest_util"], 4) if use.get("busiest_util") else None,
                tiles=tiles, fmax_mhz=round(sum(f) / len(f), 3) if f else None,
                fmax_seed_mhz=" ".join(f"{v:.3f}" for v in f), fmax_min_mhz=round(min(f), 3) if f else None,
                fmax_max_mhz=round(max(f), 3) if f else None,
                vpr_gib=max((fl.get("vpr_gib") or 0 for fl in flows), default=None) or None,
                vpr_h=round(sum(fl.get("wall_s") or 0 for fl in flows) / len(flows) / 3600, 2) if flows else None)


def read(folder: Path) -> dict | None:
    f = folder / "vtr.json"
    return json.loads(f.read_text()) if f.is_file() else None


def extras(bd: Path) -> dict:
    """The extra seed folders of a build (a number that is not a seed of the plan): seed -> record or None."""
    out = {}
    for x in (bd.iterdir() if bd.is_dir() else ()):
        if x.is_dir() and x.name.isdigit() and int(x.name) not in status.SEEDS:
            out[int(x.name)] = read(x)
    return out


def rows(root: Path = status.RUN) -> list:
    procs, out = status.processes(), []
    with tempfile.TemporaryDirectory(dir=STUDY / "work" / "tmp", prefix="collect_") as tmp:
        for v, s in status.plan():
            for dm in status.planned(v, s):
                p = status.point(v, s, dm, procs, Path(tmp), runs=root)
                seeds = {k: dict(state=x["state"], text=x["text"], rec=read(x["folder"])) for k, x in p["seeds"].items()}
                bd = status.build_dir(v, s, dm, root)
                r = merge(v, NO_XBAR if v == "dsp" else s, dm, seeds, extras(bd))
                r["build_dir"] = str(bd.relative_to(STUDY.parent)) if bd.is_relative_to(STUDY.parent) else str(bd)
                out.append(r)
    return out


def write(rs: list, path: Path) -> None:
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLS)
        wr.writeheader()
        for r in rs:
            wr.writerow({k: "" if r.get(k) is None else r[k] for k in COLS})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv")
    ap.add_argument("-v", action="store_true", help="one line for each point")
    a = ap.parse_args(argv)
    rs = rows()
    if a.v:
        for r in rs:
            print(f"{r['head']:<10} {r['dpe_size']:<8} {r['d_model']:>4}  seeds {r['seeds'] or '-':<9} "
                  f"Fmax {r.get('fmax_mhz') or '-':>8}  tiles {r.get('tiles') or '-':>6}  {r['note']}")
    done = sum(1 for r in rs if r["done"] == len(status.SEEDS))
    wait = [f"{r['head']} {r['dpe_size']} {r['d_model']}" for r in rs if r["done"] < len(status.SEEDS)]
    print(f"{len(rs)} points: {done} done (3 seeds valid or accepted), {sum(r['valid'] for r in rs)} with an Fmax"
          + (f"; not done: {', '.join(wait)}" if wait else ""))
    for r in rs:
        if r["accepted"] or r["extra"]:
            print(f"  {r['head']} {r['dpe_size']} d_model {r['d_model']}: Fmax {r['fmax_mhz']} MHz from seeds "
                  f"{r['seeds']}" + (f"; accepted seed {r['accepted']}" if r["accepted"] else "")
                  + (f"; extra seed {r['extra']} (not in the mean)" if r["extra"] else ""))
    if a.csv:
        write(rs, Path(a.csv))
        print(f"csv: {a.csv} ({len(rs)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
