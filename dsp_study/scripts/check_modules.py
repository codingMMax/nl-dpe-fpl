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
The full-precision folders (exp.md D40: dsp/full_precision/ and hybrid/full_precision/) are a second group with the
same checks 1, 3 (the table of dsp/full_precision/ref.py), 4 and 5, and with two more:
  6. each of the two folders has the same .v files as its parent folder;
  7. a module of a head file that the stage does not change is the text of the parent's head file (FP_SAME).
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
sys.path.insert(0, str(STUDY / "dsp" / "full_precision"))
import gen_nl_table  # noqa: E402
import ref as fp_ref  # noqa: E402  (dsp/full_precision/ref.py: the table of the exp unit)

VARIANTS = ("dpe", "dsp", "hybrid")
KERNELS = ("proj.v", "dimm.v", "softmax.v")       # the kernel files that a head includes (scripts/gen.py STUDY_DEPS)
COPIES = {"hybrid/proj.v": "dpe/proj.v", "hybrid/dimm.v": "dsp/dimm.v", "hybrid/softmax.v": "dsp/softmax.v"}
FP = ("dsp/full_precision", "hybrid/full_precision")          # the second group (exp.md D40), each with its parent
FP_COPIES = {"hybrid/full_precision/proj.v": "dpe/proj.v", "hybrid/full_precision/dimm.v": "dsp/full_precision/dimm.v",
             "hybrid/full_precision/softmax.v": "dsp/full_precision/softmax.v", "hybrid/full_precision/nl.v": "hybrid/nl.v",
             "dsp/full_precision/tb/int_sop_4.v": "tb/int_sop_4.v"}
# head file -> (the parent's head file, the modules that the full-precision stage does not change)
FP_SAME = {"dsp/full_precision/attention.v": ("dsp/attention.v", ("o_rows",)),
           "hybrid/full_precision/attention.v": ("hybrid/attention.v", ("xpose", "pack", "o_rows", "hybrid_attention_o"))}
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
    rtl = {}                                       # module -> (rtl/vtr file name, text)
    for f in sorted((ROOT / "rtl" / "vtr").glob("*.v")):
        for name, text in modules(f.read_text()).items():
            rtl[name] = (f.name, text)
    bad = 0

    def report(name: str, where: str, ok: bool, why: str = "") -> None:
        nonlocal bad
        bad += not ok
        print(f"{'ok  ' if ok else 'DIFF'} {name:<24} {where}" + (f"  ({why})" if why else ""))

    def show(x: str, y: str, lx: str, ly: str) -> None:
        if a.diff:
            sys.stdout.writelines(difflib.unified_diff(x.splitlines(True), y.splitlines(True), lx, ly))

    def group(variants: tuple, table: str, table_name: str, with_rtl: bool) -> int:
        """Checks 1 to 4 on the files of one group of folders; returns the number of its modules."""
        study = {}                                 # module -> {file relative to dsp_study/: text}
        for v in variants:
            for f in sorted((STUDY / v).glob("*.v")):
                for name, text in modules(f.read_text()).items():
                    study.setdefault(name, {})[str(f.relative_to(STUDY))] = text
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
            if with_rtl and name in rtl:               # 2. the dpe copies are rtl/vtr's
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
                    report(name, f"{f} {'=' if same else '!='} {table_name}", same)
                    if not same:
                        show(table, copies[f], table_name, f)
        for v in variants:                             # 4. a head file defines no module of a kernel file of its folder
            head = f"{v}/attention.v"
            kern = {f"{v}/{k}" for k in KERNELS}
            again = sorted(n for n, c in study.items() if head in c and kern & set(c))
            report("(head file)", f"{head}: {len(again)} modules of the kernel files of {v}/"
                   + (f": {', '.join(again)}" if again else ""), not again)
        return len(study)

    def copies_of(pairs: dict) -> None:                # 5. a kernel file is the file of its source, byte for byte
        for copy, src in pairs.items():
            x, y = (STUDY / src).read_text(), (STUDY / copy).read_text()
            report("(kernel file)", f"{copy} {'=' if x == y else '!='} {src}, byte for byte", x == y)
            if x != y:
                show(x, y, src, copy)

    n_base = group(VARIANTS, modules(gen_nl_table.render())["nl_table"], "gen_nl_table.render()", True)
    copies_of(COPIES)
    n_fp = group(FP, fp_ref.nl_table_text(), "dsp/full_precision/ref.py nl_table_text()", False)
    copies_of(FP_COPIES)
    for v in FP:                                       # 6. the same .v files as the parent folder
        mine = sorted(f.name for f in (STUDY / v).glob("*.v"))
        theirs = sorted(f.name for f in (STUDY / v).parent.glob("*.v"))
        report("(file set)", f"{v}: {', '.join(mine)}" + ("" if mine == theirs else f" != {', '.join(theirs)}"), mine == theirs)
    for head, (parent, names) in FP_SAME.items():      # 7. the modules of a head file that the stage does not change
        x, y = modules((STUDY / parent).read_text()), modules((STUDY / head).read_text())
        for name in names:
            same = name in x and x.get(name) == y.get(name)
            report(name, f"{head} {'=' if same else '!='} {parent}", same)
            if not same:
                show(x.get(name, ""), y.get(name, ""), parent, head)
    print(f"{'ok' if not bad else f'{bad} difference(s)'}: {n_base} modules in {', '.join(VARIANTS)}; {n_fp} modules in "
          f"{', '.join(FP)}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
