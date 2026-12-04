#!/usr/bin/env python3
"""vtr.py — a generated circuit through VTR on the study's arch: Parmys elaboration (the top and the `dpe` count), the
flow (Parmys, ABC, VPR; route channel width 300, arch/clock.sdc, one seed), then the gates: the placed crossbars and
DSPs against the expected counts, the .abc.blif cell counts, no folded reset (`always-active SRST` in parmys.out), the
device size, the tiles and the area. One build is one flow run at VPR's own device size. A caller that wants more
gives the list of target utilizations: each entry is one full flow run, and the list stops at the first pass."""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent             # dsp_study/scripts/
STUDY = HERE.parent                                # dsp_study/
ROOT = STUDY.parent                                # the repository
sys.dont_write_bytecode = True
if str(ROOT / "dse" / "vtr") not in sys.path:
    sys.path.insert(0, str(ROOT / "dse" / "vtr"))
import smoke  # noqa: E402

smoke.SDC = STUDY / "arch" / "clock.sdc"          # the study's copy of the flow's clock constraint (dse/vtr/clock.sdc)

ONE = (None,)                      # the default of build(): one flow run at VPR's own device size
UTIL = (None, 0.5, 0.25, 0.11)     # the retry list of the small blocks: VPR's auto size counts DSPs but not their
#                                     chains (the 128-DSP DIMM needed 0.11). A retry is a full flow run that needs the
#                                     user's approval (2026-11-14), so build() uses this list only when a caller gives it
MWTA = 66117                       # the stage-1 area model: cells x 66,117 MWTA (CLAUDE.md)


def xbar_cells(arch: Path) -> int:
    """The grid cells of one crossbar tile: width x height of the `wc` tile in the arch file (6 at 128x64, 18 at 512x128)."""
    m = re.search(r'<tile name="wc" height="(\d+)" width="(\d+)"', Path(arch).read_text(encoding="utf-8"))
    if not m:
        raise ValueError(f"{arch}: no wc tile with a height and a width")
    return int(m.group(1)) * int(m.group(2))


def parse_util(text: str) -> tuple:
    """'none', '0.11' or 'none,0.5,0.25,0.11' -> the target utilizations of the flow runs, in order (None: VPR's own
    device size). A value must be above 0 and at most 1, and a list must not repeat a value."""
    out = []
    for w in str(text).split(","):
        w = w.strip().lower()
        if w == "none":
            out.append(None)
            continue
        try:
            u = float(w)
        except ValueError:
            raise ValueError(f"target utilization {w!r}: not 'none' and not a number") from None
        if not 0 < u <= 1:                 # also false for NaN
            raise ValueError(f"target utilization {w!r}: must be above 0 and at most 1")
        out.append(u)
    if len(set(out)) != len(out):
        raise ValueError(f"target utilizations {text!r}: a value occurs two times")
    return tuple(out)


def gates(sdir: Path) -> dict:
    g = {}
    blifs = [b for b in sdir.glob("*.abc.blif") if ".raw." not in b.name]
    if blifs:
        t = blifs[0].read_text(errors="replace")
        g.update(blif=blifs[0].name, dpe_cells=len(re.findall(r"^\.subckt dpe\b", t, re.M)),
                 dsp_cells=len(re.findall(r"^\.subckt (?:int_sop_4|int_sop_2|mult_add_int_27x27)\b", t, re.M)),
                 ram_atoms=len(re.findall(r"^\.subckt (?:single|dual)_port_ram\b", t, re.M)),
                 latches=len(re.findall(r"^\.latch\b", t, re.M)))
    po = sdir / "parmys.out"
    if po.exists():
        t = po.read_text(errors="replace")
        g.update(always_active_srst=t.count("always-active SRST"), setting_constant=t.count("Setting constant"))
    log = smoke.find_vpr_log(sdir)
    if log.exists():
        m = re.search(r"FPGA sized to (\d+) x (\d+)", log.read_text(errors="replace"))
        if m:
            g["device"] = f"{m.group(1)}x{m.group(2)}"
    return g


def elab(src: Path, top: str, arch: Path, work: Path, expected: dict) -> dict:
    src, arch, work = Path(src).resolve(), Path(arch).resolve(), Path(work).resolve()   # VTR gets absolute paths
    work.mkdir(parents=True, exist_ok=True)
    e = smoke.elab(src, arch, work)
    out = dict({k: v for k, v in e.items() if k != "mems"}, mems=len(e.get("mems", [])))
    out["ok"] = e["rc"] == 0 and e.get("top") == top and e.get("dpe") == expected["dpe"]
    if not out["ok"]:
        out["error"] = f"elaboration: rc {e['rc']}, top {e.get('top')} (expected {top}), dpe {e.get('dpe')} (expected {expected['dpe']})"
    return out


def build(src: Path, top: str, arch: Path, work: Path, seed: int, expected: dict, util: tuple = ONE) -> dict:
    """Elaboration, one flow run for each entry of `util` until one passes, the gates. Returns the record stored
    under result.json['vtr']."""
    util = tuple(util)
    if not util or any(u is not None and not 0 < u <= 1 for u in util):
        raise ValueError(f"util {util!r}: one or more entries, each None or above 0 and at most 1")
    src, arch, work = Path(src).resolve(), Path(arch).resolve(), Path(work).resolve()   # VTR gets absolute paths
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    out = dict(top=top, arch=str(arch), seed=seed, expected=expected, ok=False)
    e = elab(src, top, arch, work, expected)
    out["elab"] = e
    if not e["ok"]:
        out["error"] = e["error"]
        out["wall_s"] = round(time.time() - t0, 1)
        return out
    attempts, orig, f = [], smoke.build_vtr_command, None
    for u in util:
        smoke.build_vtr_command = orig if u is None else (lambda *a, _u=u, **k: orig(*a, **k) + ["--target_utilization", str(_u)])
        try:
            f = smoke.flow(src, arch, work, seed)
        finally:
            smoke.build_vtr_command = orig
        attempts.append(dict(target_utilization=u, rc=f["rc"], wall_s=f["wall_s"], fmax_mhz=f.get("fmax_mhz")))
        if f["rc"] == 0:                   # a smaller utilization answers a placement failure, nothing else
            break
    out.update(attempts=attempts, target_utilization=attempts[-1]["target_utilization"], flow=f)
    g = gates(work / f"s{seed}")
    out["gates"] = g
    res = f.get("resources") or {}
    checks = dict(flow=f["rc"] == 0 and bool(f.get("fmax_mhz")),
                  crossbars=res.get("wc", 0) == expected["dpe"] and g.get("dpe_cells") == expected["dpe"],
                  dsps=res.get("dsp_top", 0) == expected["dsp"] and g.get("dsp_cells") == expected["dsp"],
                  no_folded_reset=g.get("always_active_srst") == 0)
    out["checks"] = checks
    out["ok"] = all(checks.values())
    if not out["ok"]:
        out["error"] = "failed: " + ", ".join(k for k, v in checks.items() if not v)
    if res:
        out["tiles"] = res.get("clb", 0) + xbar_cells(arch) * res.get("wc", 0) + 4 * res.get("dsp_top", 0) + 2 * res.get("memory", 0)
        out["area_mm2"] = round(out["tiles"] * MWTA * 47.5538 / 1404258963, 4)
    out["wall_s"] = round(time.time() - t0, 1)
    return out
