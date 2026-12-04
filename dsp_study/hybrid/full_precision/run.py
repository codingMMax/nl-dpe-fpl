#!/usr/bin/env python3
"""run.py: the driver of the full-precision Hybrid head (PLAN.md of this folder, exp.md D40). It launches the
simulations of hybrid/full_precision/, with the steps of scripts/run.py.
  run.py ref <core|head>                the inputs and the expected outputs of the smallest case, for a manual check
  run.py sim core [--jobs 8]            iverilog on attn_core of this folder with Q, K and O of 8 bits: each word of O
                                        against ref.py, the FIFO monitors, the events, and O against a float64 attention
  run.py sim head [--small] [--dpe RxC] iverilog on hybrid_attention_o at d_model 128 and n = 128 (the crossbars are
                                        the simulation twins of rtl/sim): each plane word of Y against ref.py.
                                        --small: 32 tokens, d_model 64, d 32. --dpe: the crossbar, default 128x64
  run.py vtr <d_model> <RxC> [--dry]    one build of hybrid_attention_o at n = 2048: the synthesis, then VPR for the
                                        seeds 11, 13 and 17. --dry prints the top, the expected counts and the folders,
                                        and starts no flow. A VTR run starts only on the user's go
  run.py table                          the six builds of the plan against the points of the page
The driver uses ref.py, the testbenches and the functions of dsp/full_precision/run.py: this folder has no second copy
of them. dimm.v and softmax.v are byte copies of dsp/full_precision/ (scripts/check_modules.py), and their checks run
there. Run files: dsp_study/work/full_precision/ (git does not track work/): hybrid/ for the simulations, vtr_run/ for
the builds."""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent             # dsp_study/hybrid/full_precision/
STUDY = HERE.parents[1]                            # dsp_study/
ROOT = STUDY.parent                                # the repository
WORK = STUDY / "work" / "full_precision" / "hybrid"
sys.dont_write_bytecode = True


def dsp_driver():
    """The driver of dsp/full_precision/, by its path (it has the file name of this driver)."""
    spec = importlib.util.spec_from_file_location("fp_run_dsp", STUDY / "dsp" / "full_precision" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fp = dsp_driver()
CORE_SRC = [HERE / f for f in ("softmax.v", "dimm.v", "attention.v")]
# the head: the crossbar kernel gemm_top is the simulation twin of rtl/sim (proj.v of this folder is the VTR text)
HEAD_SRC = CORE_SRC + [ROOT / "rtl" / "sim" / "gemm_top.v", ROOT / "rtl" / "sim" / "dpe_nldpe.v"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="step", required=True)
    sub.add_parser("ref").add_argument("module", choices=("core", "head"))
    sm = sub.add_parser("sim")
    sm.add_argument("module", choices=("core", "head"))
    sm.add_argument("--jobs", type=int, default=8, help="the cases of `sim core` that run together (default 8)")
    sm.add_argument("--small", action="store_true", help="`sim head`: 32 tokens, d_model 64, d 32")
    sm.add_argument("--dpe", default="128x64", help="`sim head`: the crossbar size RxC (default 128x64)")
    v = sub.add_parser("vtr")
    v.add_argument("d_model", type=int, choices=sorted({dm for hd, _, dm in fp.POINTS if hd == "hybrid"}))
    v.add_argument("dpe", choices=sorted({sz for hd, sz, _ in fp.POINTS if hd == "hybrid"}), help="the crossbar size RxC")
    v.add_argument("--dry", action="store_true", help="print the top, the arch file and the folder; start no flow")
    sub.add_parser("table")
    a = ap.parse_args(argv)
    if a.step == "table":
        return fp.table()
    if a.step == "vtr":
        return fp.vtr_build("hybrid", a.dpe, a.d_model, a.dry)
    if a.step == "ref":
        print(fp.ref.show_head("hybrid") if a.module == "head" else fp.ref.show("core"))
        return 0
    if a.module == "core":
        r = fp.sim_core(out=WORK / "sim" / "core", jobs=a.jobs, heads=("hybrid",), src=CORE_SRC)
    else:
        r = fp.sim_head(out=WORK / "sim" / "head", small=a.small, variant="hybrid", src=HEAD_SRC, dpe=a.dpe)
    return 1 if r["wrong"] else 0


if __name__ == "__main__":
    sys.exit(main())
