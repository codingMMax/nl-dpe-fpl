#!/usr/bin/env python3
"""test_arch_vtr.py — the FPGA with no DPE column (scripts/arch.py original) and the number of flow runs of one build
(scripts/vtr.py build, parse_util). No test starts VTR: the tests of build() replace the elaboration and the flow
with functions that record their calls.
Run: python3 tb/test_arch_vtr.py  (one line per test, exit 1 on a failure)."""
from __future__ import annotations

import math
import re
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import arch  # noqa: E402
import vtr  # noqa: E402


def raises(fn, *a, **k) -> bool:
    try:
        fn(*a, **k)
    except (ValueError, FileNotFoundError):
        return True
    return False


def layout(text: str) -> str:
    return re.search(r"<layout>.*?</layout>", text, re.S).group(0)


def fixed(cols: str) -> str:
    return f'<a/>\n  <layout>\n    <fixed_layout name="s" width="40" height="40">\n{cols}    </fixed_layout>\n  </layout>\n<b/>'


COLS = ''.join(f'      <col type="EMPTY" startx="{x}" starty="1" priority="19"/>\n'
               f'      <col type="{k}" startx="{x}" starty="1" priority="20"/>\n'
               for x, k in ((2, "memory"), (6, "dsp_top"), (18, "memory"), (22, "dsp_top")))


# ---- the FPGA with no DPE column ------------------------------------------------------------------------------------------
def t_original_has_the_auto_layout_and_no_wc_column():
    lay = layout(arch.derive_original())
    assert lay.count("<auto_layout") == 1 and "fixed_layout" not in lay
    assert 'type="wc"' not in lay
    assert re.findall(r'<col type="(\w+)" startx="(\d+)" starty="1" repeatx="(\d+)"', lay) == \
        [("dsp_top", "6", "16"), ("memory", "2", "16")]


def t_original_differs_from_the_study_file_by_the_wc_line_only():
    """The auto layout of the two FPGAs: the same lines, apart from the `wc` column of the study's file."""
    def lines(text):
        block = re.search(r"<auto_layout.*?</auto_layout>", text, re.S).group(0)
        return [ln.strip() for ln in block.splitlines()]
    study = lines(arch.derive(128, 64))
    assert [ln for ln in study if 'type="wc"' not in ln] == lines(arch.derive_original())
    assert sum('type="wc"' in ln for ln in study) == 1


def t_original_changes_the_layout_only():
    src, new = arch.ORIGINAL.read_text(encoding="utf-8"), arch.derive_original()
    cut = lambda t: re.sub(r"<layout>.*?</layout>", "", t, flags=re.S)           # noqa: E731
    assert cut(src) == cut(new)
    assert arch.original().read_text(encoding="utf-8") == new                    # the file in arch/ is the derived text


def t_original_refuses_other_layouts():
    assert layout(arch.derive_original(fixed(COLS))).count("<auto_layout") == 1  # the small good case
    assert raises(arch.derive_original, "<a/><layout></layout>")                 # no fixed layout
    assert raises(arch.derive_original, fixed(COLS) + fixed(COLS))               # two fixed layouts
    assert raises(arch.derive_original, fixed(COLS).replace("<b/>", "<auto_layout/>"))
    assert raises(arch.derive_original, fixed(COLS.replace('startx="22"', 'startx="21"')))   # a DSP column off the period
    assert raises(arch.derive_original, fixed(COLS.replace('"memory" startx="2"', '"memory" startx="3"')))
    assert raises(arch.derive_original, fixed(COLS.replace('type="dsp_top"', 'type="clb"')))  # no DSP column
    assert raises(arch.derive_original, fixed(COLS + '      <col type="wc" startx="14" starty="1" priority="22"/>\n'))


# ---- the flow runs of one build -------------------------------------------------------------------------------------------
def t_parse_util():
    assert vtr.parse_util("none") == (None,) and vtr.parse_util(" None ") == (None,)
    assert vtr.parse_util("0.11") == (0.11,) and vtr.parse_util("1") == (1.0,)
    assert vtr.parse_util("none,0.5,0.25,0.11") == vtr.UTIL
    for bad in ("", "none,", "0", "-0.1", "1.01", "nan", "inf", "abc", "0.5,0.5", "none,none", "0.5;0.25"):
        assert raises(vtr.parse_util, bad), bad


class Fake:
    """Replaces vtr.elab and smoke.flow: no tool starts. `rcs` is the return code of each flow run, in order."""

    def __init__(self, rcs):
        self.rcs, self.calls = list(rcs), []

    def __enter__(self):
        self.keep = (vtr.elab, vtr.smoke.flow, vtr.smoke.build_vtr_command)
        vtr.elab = lambda *a, **k: dict(ok=True)
        vtr.smoke.build_vtr_command = lambda *a, **k: ["flow"]

        def flow(src, arch_file, work, seed):
            self.calls.append(vtr.smoke.build_vtr_command())                     # the command of this run
            return dict(rc=self.rcs[len(self.calls) - 1], wall_s=1.0, fmax_mhz=100.0, resources={})
        vtr.smoke.flow = flow
        return self

    def __exit__(self, *exc):
        vtr.elab, vtr.smoke.flow, vtr.smoke.build_vtr_command = self.keep


def build(rcs, **kw):
    with tempfile.TemporaryDirectory() as d, Fake(rcs) as f:
        r = vtr.build(Path(d) / "a.v", "top", arch.OUT / "original_auto.xml", Path(d) / "w", 11, dict(dpe=0, dsp=0), **kw)
        assert vtr.smoke.build_vtr_command() == ["flow"]                         # the command is back to the original
    return r, f.calls


def t_one_flow_run_by_default_also_on_a_failure():
    r, calls = build([1, 0, 0, 0])
    assert calls == [["flow"]]                                                   # one run, VPR's own device size
    assert [a["target_utilization"] for a in r["attempts"]] == [None] and r["attempts"][0]["rc"] == 1
    assert r["ok"] is False and "flow" in r["error"]
    r, calls = build([0])
    assert len(calls) == 1 and r["checks"]["flow"] is True


def t_one_flow_run_at_a_given_target():
    r, calls = build([0], util=(0.11,))
    assert calls == [["flow", "--target_utilization", "0.11"]]
    assert r["target_utilization"] == 0.11 and len(r["attempts"]) == 1


def t_a_given_list_stops_at_the_first_pass():
    r, calls = build([1, 1, 0, 0], util=vtr.UTIL)
    assert calls == [["flow"], ["flow", "--target_utilization", "0.5"], ["flow", "--target_utilization", "0.25"]]
    assert [a["rc"] for a in r["attempts"]] == [1, 1, 0] and r["target_utilization"] == 0.25
    r, calls = build([1, 1, 1, 1], util=vtr.UTIL)                                # no pass: the list ends, no more runs
    assert len(calls) == 4 and r["ok"] is False


def t_build_refuses_a_bad_list_before_a_run():
    for bad in ((), (0,), (1.5,), (-0.1,), (math.nan,), (None, 2)):
        with Fake([0]) as f:
            assert raises(vtr.build, Path("a.v"), "top", arch.OUT / "original_auto.xml", Path(tempfile.gettempdir()) / "x",
                          11, dict(dpe=0, dsp=0), util=bad), bad
            assert f.calls == []


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((k, f) for k, f in globals().items() if k.startswith("t_")):
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as e:
            fails += 1
            print(f"FAIL {name}: {e}")
    sys.exit(1 if fails else 0)
