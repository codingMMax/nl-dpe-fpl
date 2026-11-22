#!/usr/bin/env python3
"""arch.py — the study's FPGA for a crossbar R x C: the DSE's auto arch (dse/vtr/arch/nl_dpe_<R>x<C>_auto.xml) with the
`wc` column moved from startx 6 to 14, off the DSP column at 6, so one auto layout carries crossbars and DSPs
(2026-11-06; the 128x64 file was derived by hand then, and this derivation reproduces it byte for byte). The derived
files live in dsp_study/arch/ beside the flow's clock.sdc; run.py calls both() before every build.
The FPGA with no DPE column (the user, 2026-11-15; the reference FPGA of the DSP-only head): the original of DSE stage 2
(dse/stage2/arch/original.xml, fixed 317 x 317) with the auto size, which is the auto layout above without its `wc` line.

  arch.py 128x64        derives arch/nl_dpe_128x64_auto_both.xml (rewritten only if different), prints the path
  arch.py original      derives arch/original_auto.xml, prints the path
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent             # dsp_study/scripts/
STUDY = HERE.parent                                # dsp_study/
ROOT = STUDY.parent                                # the repository
SRC = ROOT / "dse" / "vtr" / "arch"
OUT = STUDY / "arch"
WC_FROM, WC_TO = 6, 14
ORIGINAL = ROOT / "dse" / "stage2" / "arch" / "original.xml"
PERIOD, DSP_X, MEM_X = 16, 6, 2                    # one DSP column and one memory column in each 16 columns
AUTO = f"""    <!-- dsp_study/scripts/arch.py: dse/stage2/arch/original.xml with the auto size; no DPE column -->
    <auto_layout aspect_ratio="1.0">
      <perimeter type="io" priority="101"/>
      <corners type="EMPTY" priority="102"/>
      <fill type="clb" priority="10"/>
      <col type="dsp_top" startx="{DSP_X}" starty="1" repeatx="{PERIOD}" priority="20"/>
      <col type="memory" startx="{MEM_X}" starty="1" repeatx="{PERIOD}" priority="20"/>
    </auto_layout>"""


def derive(R: int, C: int) -> str:
    src = SRC / f"nl_dpe_{R}x{C}_auto.xml"
    if not src.exists():
        raise FileNotFoundError(f"{src}: no DSE arch for {R}x{C}")
    text = src.read_text(encoding="utf-8")
    if not re.search(r'<col type="dsp_top" startx="6" ', text):
        raise ValueError(f"{src.name}: the DSP column is not at startx 6; the wc move needs a look")
    new, n = re.subn(rf'(<col type="wc" startx=")({WC_FROM})(")', rf"\g<1>{WC_TO}\3", text)
    if n != 1:
        raise ValueError(f"{src.name}: expected one wc column at startx {WC_FROM}, found {n}")
    return new


def both(R: int, C: int) -> Path:
    """The path of the study's arch for R x C, derived if missing or stale."""
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / f"nl_dpe_{R}x{C}_auto_both.xml"
    text = derive(R, C)
    if not dst.exists() or dst.read_text(encoding="utf-8") != text:
        dst.write_text(text, encoding="utf-8")
    return dst


def derive_original(text: str | None = None) -> str:
    """The original of DSE stage 2 with its fixed layout replaced by the auto layout AUTO. The fixed layout must have
    the columns that AUTO repeats (DSP at 6 + 16 k, memory at 2 + 16 k) and no `wc` column."""
    text = ORIGINAL.read_text(encoding="utf-8") if text is None else text
    blocks = re.findall(r"[ \t]*(?:<!--[^\n]*-->\n[ \t]*)?<fixed_layout\b.*?</fixed_layout>", text, re.S)
    if len(blocks) != 1 or "<auto_layout" in text:
        raise ValueError(f"{ORIGINAL.name}: expected one fixed layout and no auto layout, found {len(blocks)} fixed")
    cols = re.findall(r'<col type="(\w+)" startx="(\d+)"', blocks[0])
    for kind, x0 in (("dsp_top", DSP_X), ("memory", MEM_X)):
        xs = sorted(int(x) for k, x in cols if k == kind)
        if not xs or xs != [x0 + PERIOD * i for i in range(len(xs))]:
            raise ValueError(f"{ORIGINAL.name}: the {kind} columns are not at {x0} + {PERIOD} k: {xs[:4]}")
    other = sorted({k for k, _ in cols} - {"dsp_top", "memory", "EMPTY"})
    if other:
        raise ValueError(f"{ORIGINAL.name}: the fixed layout has columns of {other}")
    return text.replace(blocks[0], AUTO)


def original() -> Path:
    """The path of the FPGA with no DPE column and the auto size, derived if missing or stale."""
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / "original_auto.xml"
    text = derive_original()
    if not dst.exists() or dst.read_text(encoding="utf-8") != text:
        dst.write_text(text, encoding="utf-8")
    return dst


def main(argv=None) -> int:
    a = (argv if argv is not None else sys.argv[1:]) or ["128x64"]
    if a[0] == "original":
        print(original())
        return 0
    R, C = map(int, a[0].split("x"))
    print(both(R, C))
    return 0


if __name__ == "__main__":
    sys.exit(main())
