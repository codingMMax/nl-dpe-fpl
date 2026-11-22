#!/usr/bin/env python3
"""gen.py — writes the launch file of one variant's block at one shape: the workload file dsp_study/<variant>/<workload>.v,
the files of the same folder whose modules it instantiates (STUDY_DEPS: a head file holds only the modules of the head,
README.md "Layout"), and a VTR top carrying the block's parameters (dse/vtr/smoke.py circuit(): ports up to 2048
bits are pins, wider ones fold through a 32-bit shift register). The file is work/gen/<variant>/<RxC>/<block>_<size>.v,
its top module <module>_<point>. run.py calls emit(); the command line below does one block.
A head with the output projection (the block attention_o): each port is a pin at any width.
  gen.py <dpe|hybrid|dsp> <block> <shape> [--dpe 128x64]"""
from __future__ import annotations

import argparse
import datetime
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent             # dsp_study/scripts/
STUDY = HERE.parent                                # dsp_study/
ROOT = STUDY.parent                                # the repository
sys.dont_write_bytecode = True
for _p in (ROOT / "dse" / "vtr", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import mapping  # noqa: E402
import smoke  # noqa: E402

GEN = STUDY / "work" / "gen"

# (variant, block) -> the workload file and the module the VTR top wraps; a head's two DIMM instances share one file
FILES = {
    ("dpe", "proj"): ("dpe/proj.v", "gemm_top"),
    ("dpe", "dimm_qk"): ("dpe/dimm.v", "dimm_tile_top"),
    ("dpe", "dimm_pv"): ("dpe/dimm.v", "dimm_tile_top"),
    ("dpe", "softmax"): ("dpe/softmax.v", "dpe_online_softmax"),
    ("dpe", "nl"): ("dpe/nl.v", "nl_acam"),
    ("dpe", "attention"): ("dpe/attention.v", "att_head"),
    ("dsp", "proj"): ("dsp/proj.v", "dsp_proj"),
    ("dsp", "dimm_qk"): ("dsp/dimm.v", "dsp_dimm"),
    ("dsp", "dimm_pv"): ("dsp/dimm.v", "dsp_dimm"),
    ("dsp", "softmax"): ("dsp/softmax.v", "dsp_softmax"),
    ("dsp", "nl"): ("dsp/nl.v", "nl_clb"),
    ("dsp", "attention"): ("dsp/attention.v", "dsp_attention"),
    ("hybrid", "proj"): ("hybrid/proj.v", "gemm_top"),                      # hybrid/proj.v = dpe/proj.v
    ("hybrid", "dimm_qk"): ("hybrid/dimm.v", "dsp_dimm"),
    ("hybrid", "dimm_pv"): ("hybrid/dimm.v", "dsp_dimm"),
    ("hybrid", "nl"): ("hybrid/nl.v", "nl_acam"),
    ("hybrid", "softmax"): ("hybrid/softmax.v", "dsp_softmax"),
    ("hybrid", "attention"): ("hybrid/attention.v", "hybrid_attention"),
    ("dpe", "attention_o"): ("dpe/attention.v", "dpe_attention_o"),          # the head with the output projection
    ("dsp", "attention_o"): ("dsp/attention.v", "dsp_attention_o"),
    ("hybrid", "attention_o"): ("hybrid/attention.v", "hybrid_attention_o"),
}
# the rtl/ modules a workload file instantiates but does not hold (their twins differ between VTR and simulation): none.
# Each folder holds its kernels: hybrid/proj.v is dpe/proj.v, the text of rtl/vtr/gemm_top.v.
RTL_VTR = {}
# the files of the same folder whose modules a workload file instantiates (2026-11-13: a module is defined one time in a
# folder; a head's file holds only the head's own modules), in the order they go before it in the launch file
STUDY_DEPS = {("dpe", "attention"): ("dpe/proj.v", "dpe/softmax.v", "dpe/dimm.v"),
              ("dsp", "attention"): ("dsp/softmax.v", "dsp/dimm.v", "dsp/proj.v"),
              ("hybrid", "attention"): ("hybrid/proj.v", "hybrid/softmax.v", "hybrid/dimm.v")}
for _v in ("dpe", "dsp", "hybrid"):
    STUDY_DEPS[(_v, "attention_o")] = STUDY_DEPS[(_v, "attention")]


NO_FOLD = ("attention_o",)           # the blocks whose top has each port as a pin (the head that is built)


def spec(variant: str, block: str) -> dict:
    """file (the workload file), top (its module for the VTR top), deps (rtl/vtr files read before it)."""
    if (variant, block) not in FILES:
        raise ValueError(f"the {variant} variant has no block {block!r} (mapping.py says which blocks a variant has)")
    rel, top = FILES[(variant, block)]
    f = STUDY / rel
    if not f.exists():
        raise FileNotFoundError(f"{rel}: the {variant} {block} is not written yet (README.md, Status)")
    return dict(file=f, top=top, deps=[ROOT / d for d in RTL_VTR.get((variant, block), ())]
                + [STUDY / d for d in STUDY_DEPS.get((variant, block), ())])


def emit(variant: str, block: str, size: str, point: str, R: int, C: int, params: dict) -> dict:
    """Writes work/gen/<variant>/<RxC>/<block>_<size>.v; returns top, path, params, module."""
    s = spec(variant, block)
    key = f"{variant}_{block}"
    smoke.MODULES[key] = dict(file=s["file"], top=s["top"], deps=s["deps"], points=None, expected=lambda p: 0)
    wide = smoke.WIDE
    if block in NO_FOLD:               # each port is a pin at any width: a fold register is not part of the head
        smoke.WIDE = 1 << 30
    try:
        top, text, _, p = smoke.circuit(key, point, params)
    finally:
        smoke.WIDE = wide
    out = GEN / variant / f"{R}x{C}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{block}_{size}.v"
    srcs = ", ".join(str(Path(d).resolve().relative_to(ROOT)) for d in [*s["deps"], s["file"]])
    path.write_text(f"// {path.name}: generated by dsp_study/scripts/gen.py on {datetime.date.today().isoformat()}: "
                    f"the {variant} {block} at {size}, crossbar {R}x{C}. Do not edit; the sources are\n// {srcs}\n\n" + text)
    return dict(top=top, path=path, params=p, module=s["top"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("variant", choices=mapping.VARIANTS)
    ap.add_argument("block")
    ap.add_argument("shape")
    ap.add_argument("--dpe", default="128x64")
    a = ap.parse_args(argv)
    R, C = mapping.parse_dpe(a.dpe)
    blk = mapping.resolve(a.block, a.shape, R, C)
    v = blk["variants"][a.variant]
    if v["status"] != "ready":
        print(f"{a.variant} {a.block} at {a.shape}: {v['status']}")
        return 2
    r = emit(a.variant, a.block, blk["size"], blk["point"], R, C, v["params"])
    print(f"{r['path']}  top {r['top']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
