#!/usr/bin/env python3
"""check_modules.py — the gate on the study's RTL files (README.md, "Layout"): one module can be in two folders, and
a block file is complete. This gate reads every `module ... endmodule` block and checks that
  1. a module that appears in several study files is byte-identical in all of them;
  2. a module of dpe/*.v that rtl/vtr/ also holds is rtl/vtr's text (the DPE-based variant is rtl/ as it is), except
     the two bit-test clamps of dpe/softmax.v (ALLOWED below);
  3. the nl_table module (each file that holds it) is what scripts/gen_nl_table.py generates from tb/forms.py;
  4. a head file <variant>/attention.v holds no module of the kernel files of its folder (KERNELS) (the user,
     2026-11-13 and 2026-11-15: a head instantiates the modules of the kernel files, it does not define them again);
  5. each kernel file of the Hybrid head is byte-identical to the file of its source head (COPIES; the user,
     2026-11-16: the kernels are the same IP, and only attention.v holds glue between them).
Prints one line per check and exits 1 on any difference; --diff prints the unified diffs.
  check_modules.py [--diff]"""
from __future__ import annotations

import argparse
import difflib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent             # dsp_study/scripts/
STUDY = HERE.parent                                # dsp_study/
ROOT = STUDY.parent                                # the repository
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import gen_nl_table  # noqa: E402

VARIANTS = ("dpe", "dsp", "hybrid")
KERNELS = ("proj.v", "dimm.v", "softmax.v")       # the kernel files that a head includes (scripts/gen.py STUDY_DEPS)
COPIES = {"hybrid/proj.v": "dpe/proj.v", "hybrid/dimm.v": "dsp/dimm.v", "hybrid/softmax.v": "dsp/softmax.v"}
# (module, study file): a copy allowed to differ from rtl/vtr's text, and why
ALLOWED = {
    ("softmax_online_xfeed", "dpe/softmax.v"): "the clamp at -128 as a bit test (the work copy of 2026-11-07)",
    ("softmax_online_carry", "dpe/softmax.v"): "the clamp to [-128, 127] as bit tests (the work copy of 2026-11-07)",
}
MODULE = re.compile(r"^module\s+(\w+)\b.*?^endmodule\b", re.M | re.S)


def edited(name: str, f: str) -> bool:
    """A copy that the study changed on purpose."""
    return (name, f) in ALLOWED


def modules(text: str) -> dict:
    """module name -> its text, from `module <name>` to `endmodule`."""
    return {m.group(1): m.group(0) for m in MODULE.finditer(text)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--diff", action="store_true", help="print the unified diff of every difference")
    a = ap.parse_args(argv)
    study = {}                                     # module -> {file relative to dsp_study/: text}
    for v in VARIANTS:
        for f in sorted((STUDY / v).glob("*.v")):
            for name, text in modules(f.read_text()).items():
                study.setdefault(name, {})[str(f.relative_to(STUDY))] = text
    rtl = {}                                       # module -> (rtl/vtr file name, text)
    for f in sorted((ROOT / "rtl" / "vtr").glob("*.v")):
        for name, text in modules(f.read_text()).items():
            rtl[name] = (f.name, text)
    table = modules(gen_nl_table.render())["nl_table"]
    bad = 0

    def report(name: str, where: str, ok: bool, why: str = "") -> None:
        nonlocal bad
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} {name:<24} {where}" + (f"  ({why})" if why else ""))

    def show(x: str, y: str, lx: str, ly: str) -> None:
        if a.diff:
            sys.stdout.writelines(difflib.unified_diff(x.splitlines(True), y.splitlines(True), lx, ly))

    for name in sorted(study):
        copies = study[name]
        files = sorted(copies)
        if len(files) > 1:                         # 1. the study's copies agree with each other
            ref = copies[files[0]]
            for f in files[1:]:
                same = copies[f] == ref
                one_allowed = edited(name, f) != edited(name, files[0])        # one copy carries the study's edit
                why = "" if same else (ALLOWED.get((name, f)) or ALLOWED.get((name, files[0])) or "")
                report(name, f"{files[0]} {'=' if same else '!='} {f}", same or one_allowed, why)
                if not same and not one_allowed:
                    show(ref, copies[f], files[0], f)
        if name in rtl:                            # 2. the dpe copies are rtl/vtr's
            rfile, rtext = rtl[name]
            for f in files:
                if not f.startswith("dpe/"):
                    continue
                same = copies[f] == rtext
                why = ALLOWED.get((name, f), "")
                report(name, f"{f} {'=' if same else '!='} rtl/vtr/{rfile}", same or bool(why), why)
                if not same and not why:
                    show(rtext, copies[f], f"rtl/vtr/{rfile}", f)
        if name == "nl_table":                     # 3. the tables are the generator's
            for f in files:
                same = copies[f] == table
                report(name, f"{f} {'=' if same else '!='} gen_nl_table.render()", same)
                if not same:
                    show(table, copies[f], "gen_nl_table.render()", f)
    for v in VARIANTS:                             # 4. a head file defines no module of a kernel file of its folder
        head = f"{v}/attention.v"
        kern = {f"{v}/{k}" for k in KERNELS}
        again = sorted(n for n, c in study.items() if head in c and kern & set(c))
        report("(head file)", f"{head}: {len(again)} modules of the kernel files of {v}/"
               + (f": {', '.join(again)}" if again else ""), not again)
    for copy, src in COPIES.items():               # 5. the Hybrid kernel files are the files of their source heads
        x, y = (STUDY / src).read_text(), (STUDY / copy).read_text()
        report("(kernel file)", f"{copy} {'=' if x == y else '!='} {src}, byte for byte", x == y)
        if x != y:
            show(x, y, src, copy)
    print(f"{'ok' if not bad else f'{bad} difference(s)'}: {len(study)} modules in {', '.join(VARIANTS)}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
