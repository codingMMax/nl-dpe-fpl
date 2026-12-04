#!/usr/bin/env python3
"""test_exp_compare.py: the tests of dsp_study/exp_compare.py (exp.md D38). Run: python3 dsp_study/tb/test_exp_compare.py"""
from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY))
import exp_compare as ec  # noqa: E402

EVERY = np.arange(-128, 128, dtype=np.int8)


def spec_exp(y: int) -> int:
    """The spec form, written again here: the low byte of 1 + y + floor(y^2 / 2)."""
    return (1 + y + y * y // 2) & 0xFF


def raises(fn, *args) -> bool:
    try:
        fn(*args)
    except ValueError:
        return True
    return False


def t_the_table_is_256_bytes_and_has_the_spec_form_at_each_input():
    t = ec.read_table()
    assert t.shape == (256,) and t.dtype == np.uint8, (t.shape, t.dtype)
    bad = [x for x in range(-128, 128) if int(t[x & 0xFF]) != spec_exp(x)]
    assert not bad, f"the table differs from the spec form at {bad[:5]}"
    assert [int(t[0]), int(t[1]), int(t[2])] == [1, 2, 5]           # the first entries of the file


def t_acam_exp_at_the_int8_limits_and_around_zero():
    got = ec.acam_exp(np.array([-128, -1, 0, 1, 127], dtype=np.int8))
    assert got.tolist() == [129.0, 0.0, 1.0, 2.0, 0.0], got       # 8065 mod 256, the minimum, 1, 2, 8192 mod 256
    every = ec.acam_exp(EVERY)
    assert every.min() >= 0 and every.max() <= 255, "an output is one unsigned byte"
    assert every.tolist() == [float(spec_exp(int(x))) for x in EVERY]


def t_the_table_reads_the_input_as_a_byte():
    t = ec.read_table()
    got = ec.lut_exp(np.array([-1, 127, -128, 0], dtype=np.int8), t)
    assert got.tolist() == [float(t[255]), float(t[127]), float(t[128]), float(t[0])], got


def t_both_rows_give_the_same_output_on_all_256_inputs():
    assert np.array_equal(ec.acam_exp(EVERY), ec.lut_exp(EVERY, ec.read_table()))


def t_read_table_refuses_a_file_that_is_not_the_table():
    good = (STUDY / "dsp" / "softmax.v").read_text(encoding="utf-8")
    lines = good.split("\n")
    first = next(i for i, ln in enumerate(lines) if "exp8 = 8'h" in ln and "8'h00:" in ln)
    with tempfile.TemporaryDirectory() as d:
        def write(name, text):
            p = Path(d) / name
            p.write_text(text, encoding="utf-8")
            return p
        assert raises(ec.read_table, write("empty.v", ""))                               # no function exp8
        assert raises(ec.read_table, write("cut.v", good.replace("8'h00: exp8 = 8'h01;", "", 1)))   # 255 bytes
        dup = "\n".join(lines[:first] + [lines[first].replace("8'h01: exp8", "8'h00: exp8", 1)] + lines[first + 1:])
        assert raises(ec.read_table, write("dup.v", dup))                                # a repeated byte, one missing


def t_mse_is_the_mean_of_the_squared_differences():
    assert ec.mse(np.array([1.0, 2.0]), np.array([1.0, 4.0])) == 2.0
    assert ec.mse(np.array([3.0]), np.array([3.0])) == 0.0
    assert ec.mse(np.array([0.0, 0.0]), np.array([-3.0, 3.0])) == 9.0                   # a sign flip changes nothing
    assert math.isnan(ec.mse(np.array([math.nan]), np.array([1.0])))                    # NaN stays NaN
    assert raises(ec.mse, np.array([]), np.array([]))
    assert raises(ec.mse, np.array([1.0]), np.array([1.0, 2.0]))


def t_report_has_the_two_rows_and_the_exact_cell_values():
    r = ec.report(np.array([0, 0], dtype=np.int8))                  # exp(0) = 1 and both units give 1: MSE 0
    assert "DPE-based exp()" in r and "(ACAM, 0)" in r and "DSP/LUT-based exp()" in r and "(Lookup Table, 0)" in r, r
    assert "Accuracy" in r and "2 random int8 values" in r and "Same output on all 256 int8 inputs: yes" in r, r
    one = ec.report(np.array([-1], dtype=np.int8))                  # numpy: exp(-1); both units give byte 0
    want = f"{math.exp(-1) ** 2:.4g}"
    assert f"(ACAM, {want})" in one and f"(Lookup Table, {want})" in one, one


def t_the_script_runs_from_another_folder():
    with tempfile.TemporaryDirectory() as d:
        run = subprocess.run([sys.executable, str(STUDY / "exp_compare.py")], cwd=d, capture_output=True, text=True,
                             timeout=60)
    assert run.returncode == 0, run.stderr
    assert "(ACAM, " in run.stdout and "(Lookup Table, " in run.stdout and "100 random int8 values" in run.stdout


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((k, v) for k, v in globals().items() if k.startswith("t_")):
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as e:
            fails += 1
            print(f"FAIL {name}: {e}")
    sys.exit(1 if fails else 0)
