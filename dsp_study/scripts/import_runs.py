#!/usr/bin/env python3
"""import_runs.py — brings the VTR builds made before the study moved into dsp_study/ into work/runs/, so that
`run.py table` covers every row. Nothing is rebuilt (the user's decision of 2026-11-09 for the DPE blocks): a build's
record is copied as it is, with `imported_from` and a `provenance` line that the table's note column shows. Sources:
  work/dsp_study/runs/              the study's runs of 2026-11-06 .. 10: the same circuits (the launch files generated
                                    here differ from those builds' only in blank lines), except the three hybrid
                                    softmax builds of 2026-11-08, made from the template before its NL parameter
  <leftovers>/v3/work/vtr/smoke/    the stage-1 builds the DPE-based rows reuse, the PV DIMM and the head: seed 11, the
                                    DSE arch without DSP columns, rtl/vtr module for module, the study's parameters
  <leftovers>/v3/work/vtr/dse/      the stage-1 DSE sweep's head builds at the five other head shapes (no result.json:
                                    the record is read from elab/elab.json and seed 11's VPR log; seeds 13 and 17 exist
                                    beside it and are not imported)
A record is imported only if its placed crossbars and DSPs equal the mapping's expected counts. A run folder that
already has a `vtr` record is left alone. Simulations are not imported: `run.py sim` reruns them here.
  import_runs.py [--dry]"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent             # dsp_study/scripts/
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import mapping  # noqa: E402
import run  # noqa: E402
import vtr  # noqa: E402

ROOT = run.ROOT
OLD = ROOT / "work" / "dsp_study" / "runs"
S1 = Path("/mnt/vault0/jiajunh5/nl-dpe-fpl-main-leftovers/v3/work/vtr/smoke")
R, C = 128, 64
BEFORE = "built before the move, 2026-11-06..10"
NL_OLD = "built 2026-11-08 from the template before its NL parameter"
STUDY = [                                          # (variant, block, shape, folder under work/dsp_study/runs, note)
    ("dpe", "proj", "bert_tiny", "dpe/128x64/proj_bert_tiny", BEFORE),
    ("dpe", "dimm_qk", "bert_tiny", "dpe/128x64/dimm_qk_bert_tiny", BEFORE),
    ("dpe", "softmax", "bert_tiny", "dpe/128x64/softmax_bert_tiny", BEFORE),
    ("dpe", "nl", "exp", "dpe/128x64/nl_exp", BEFORE),
    ("dpe", "nl", "log", "dpe/128x64/nl_log", BEFORE),
    ("dsp", "dimm_qk", "bert_tiny", "dsp/128x64/dimm_qk_bert_tiny", BEFORE),
    ("dsp", "dimm_pv", "bert_tiny", "dsp/128x64/dimm_pv_bert_tiny", BEFORE),
    ("dsp", "nl", "exp", "dsp/128x64/nl_exp", BEFORE),
    ("dsp", "nl", "log", "dsp/128x64/nl_log", BEFORE),
    ("dsp", "softmax", "bert_tiny", "dsp/128x64/softmax_bert_tiny", BEFORE),
    ("hybrid", "softmax", "bert_tiny", "hybrid/128x64/softmax_bert_tiny", BEFORE),
    ("dpe", "softmax", "32x32x32", "softmax_dpe_S32N32D32", BEFORE),
    ("dpe", "softmax", "64x128x16", "softmax_dpe_S64N128D16", BEFORE),
    ("dpe", "softmax", "64x256x64", "softmax_dpe_S64N256D64", BEFORE),
    ("hybrid", "softmax", "32x32x32", "softmax_dsp_S32N32D32", NL_OLD),
    ("hybrid", "softmax", "64x128x16", "softmax_dsp_S64N128D16", NL_OLD),
    ("hybrid", "softmax", "64x256x64", "softmax_dsp_S64N256D64", NL_OLD),
]
STAGE1 = "the stage-1 build: seed 11, the DSE arch without DSP columns, rtl/vtr module for module"
SMOKE = [                                          # (variant, block, shape, folder under the stage-1 smokes, note)
    ("dpe", "dimm_pv", "bert_tiny", "dimm_tile_top_pv_bert_tiny_128x64_none", STAGE1),
    ("dpe", "attention", "bert_tiny", "att_head_bert_tiny_128x64_none", STAGE1),
]
DSE = Path("/mnt/vault0/jiajunh5/nl-dpe-fpl-main-leftovers/v3/work/vtr/dse")
STAGE1_DSE = "the stage-1 DSE build: seed 11 of 11/13/17, the DSE arch without DSP columns, rtl/vtr module for module"
DSE_HEADS = [("dpe", "attention", s, s, STAGE1_DSE)    # (variant, block, shape, folder prefix under the DSE builds, note)
             for s in ("bert_base", "deit_t", "vit_b_16", "jetformer_150p", "jetformer_jetclass")]


def from_smoke(d: Path) -> dict:
    """A stage-1 smoke record (dse/vtr/smoke.py: elab + flow) in the shape of vtr.build's."""
    s = json.loads((d / "result.json").read_text())
    f, res = s["flow"], s["flow"].get("resources") or {}
    log = next(iter(sorted((d / "s11").rglob("vpr_stdout.log"))), None)
    m = re.search(r"FPGA sized to (\d+) x (\d+)", log.read_text(errors="replace")) if log else None
    tiles = res.get("clb", 0) + 6 * res.get("wc", 0) + 4 * res.get("dsp_top", 0) + 2 * res.get("memory", 0)
    return dict(top=s["top"], arch=s["arch"], seed=11, expected=dict(dpe=s["expected_dpe"], dsp=0), ok=f["rc"] == 0,
                elab={k: v for k, v in s["elab"].items() if k != "mems"}, flow=f, target_utilization=None,
                gates=dict(device=f"{m.group(1)}x{m.group(2)}" if m else None), tiles=tiles,
                area_mm2=round(tiles * vtr.MWTA * 47.5538 / 1404258963, 4))


def from_dse(d: Path) -> dict:
    """A stage-1 DSE build (dse/vtr/vtr_dse.py: elab/elab.json, synth/, s11/ with VPR's log and flow.log) in the shape
    of vtr.build's record, seed 11."""
    e = json.loads((d / "elab" / "elab.json").read_text())
    sdir = d / "s11"
    log = vtr.smoke.find_vpr_log(sdir)
    text = log.read_text(errors="replace")
    wl, fm = vtr.smoke.parse_metrics(log)
    res = vtr.smoke.parse_resources(log)
    m = re.search(r"FPGA sized to (\d+) x (\d+)", text)
    a = re.search(r"Architecture file: (\S+)", text)
    ok = bool(re.search(r"\sOK \(took", (sdir / "flow.log").read_text())) and bool(fm)   # run_vtr_flow's result line
    tiles = res.get("clb", 0) + 6 * res.get("wc", 0) + 4 * res.get("dsp_top", 0) + 2 * res.get("memory", 0)
    return dict(top=e["top"], arch=a.group(1) if a else None, seed=11, expected=dict(dpe=e["dpe"], dsp=0), ok=ok,
                elab={k: v for k, v in e.items() if k != "mems"},
                flow=dict(rc=0 if ok else 1, dir=str(sdir), wirelength=wl, fmax_mhz=fm, resources=res),
                target_utilization=None, gates=dict(device=f"{m.group(1)}x{m.group(2)}" if m else None), tiles=tiles,
                area_mm2=round(tiles * vtr.MWTA * 47.5538 / 1404258963, 4))


def source(kind: str, rel: str) -> tuple:
    """(the build's folder, whether its record can be read)."""
    if kind == "dse":
        hits = sorted(DSE.glob(f"{rel}_{R}x{C}_*"))
        if len(hits) != 1:
            return DSE / f"{rel}_{R}x{C}_<{len(hits)} folders>", False
        return hits[0], (hits[0] / "elab" / "elab.json").exists() and (hits[0] / "s11" / "flow.log").exists()
    src = (OLD if kind == "study" else S1) / rel
    return src, (src / "result.json").exists()


def main(argv=None) -> int:
    dry = "--dry" in (argv if argv is not None else sys.argv[1:])
    bad = 0
    for kind, items in (("study", STUDY), ("smoke", SMOKE), ("dse", DSE_HEADS)):
        for variant, block, shape, rel, note in items:
            blk = mapping.resolve(block, shape, R, C)
            exp = blk["variants"][variant]["expected"]
            src, present = source(kind, rel)
            name = f"{variant:<6} {block}_{blk['size']:<12}"
            if not present:
                print(f"{name} MISSING {src}")
                bad += 1
                continue
            rec = (dict(json.loads((src / "result.json").read_text())["vtr"]) if kind == "study" else
                   from_smoke(src) if kind == "smoke" else from_dse(src))
            res = (rec.get("flow") or {}).get("resources") or {}
            if not rec.get("ok") or res.get("wc", 0) != exp["dpe"] or res.get("dsp_top", 0) != exp["dsp"]:
                print(f"{name} REFUSED: ok {rec.get('ok')}, placed {res.get('wc', 0)} crossbars / {res.get('dsp_top', 0)} DSPs, "
                      f"the mapping expects {exp['dpe']} / {exp['dsp']}")
                bad += 1
                continue
            d = run.folder(variant, R, C, blk)
            cur = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
            if "vtr" in cur:
                print(f"{name} kept: a vtr record is already there")
                continue
            rec["imported_from"] = str(src)
            rec["provenance"] = f"imported, {note}: {src.relative_to(ROOT) if src.is_relative_to(ROOT) else src}"
            print(f"{name} <- {src}  ({rec.get('tiles')} tiles, {(rec.get('flow') or {}).get('fmax_mhz')} MHz)")
            if not dry:
                run.do_gen(variant, blk, R, C)
                run.save(d, "vtr", rec)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
