#!/usr/bin/env python3
"""exp_compare.py: the error of the EXP unit of the heads against numpy exp (exp.md D38).
Rows: DPE-based exp() = the ACAM form of the oracle (rtl/oracle/nldpe_ref.py, mode EXP: trunc8(1 + y + floor(y^2/2)));
DSP/LUT-based exp() = the 256-entry table exp8 that dsp/softmax.v holds (hybrid/softmax.v is the same file).
Accuracy = the mean of the squared differences to numpy exp over 100 random int8 values, the same values for both rows.
An output is the unsigned byte that the softmax reads. The script builds nothing; it reads the RTL text only.
  python3 dsp_study/exp_compare.py        (from any folder)"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parent            # dsp_study/
sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY.parent / "rtl" / "oracle"))
import nldpe_ref as ref  # noqa: E402

TABLE_FILE = STUDY / "dsp" / "softmax.v"           # the softmax kernel of the DSP-only head, with its nl_table
N, SEED = 100, 0                                   # the number of int8 values, and their seed


def read_table(path=TABLE_FILE) -> np.ndarray:
    """The 256 bytes of the case table exp8 in the Verilog file, in the order of the input byte."""
    body = re.search(r"function \[7:0\] exp8;(.*?)endfunction", Path(path).read_text(encoding="utf-8"), re.S)
    if body is None:
        raise ValueError(f"{path}: no function exp8")
    entries = dict(re.findall(r"8'h([0-9a-f]{2}): exp8 = 8'h([0-9a-f]{2});", body.group(1)))
    if sorted(entries) != [f"{i:02x}" for i in range(256)]:
        raise ValueError(f"{path}: exp8 has {len(entries)} different input bytes, not 256")
    return np.array([int(entries[f"{i:02x}"], 16) for i in range(256)], dtype=np.uint8)


def acam_exp(x) -> np.ndarray:
    """The EXP of the DPE-based head: the ACAM form of the oracle, read as an unsigned byte."""
    return ref.acam_transform(np.asarray(x, dtype=np.int32), ref.MODE_EXP).view(np.uint8).astype(np.float64)


def lut_exp(x, table: np.ndarray) -> np.ndarray:
    """The EXP of the DSP-only and Hybrid heads: the table, indexed by the byte of the int8 input."""
    return table[np.asarray(x, dtype=np.int64) & 0xFF].astype(np.float64)


def mse(want: np.ndarray, got: np.ndarray) -> float:
    """The mean of the squared differences; NaN stays NaN."""
    want, got = np.asarray(want, dtype=np.float64), np.asarray(got, dtype=np.float64)
    if want.shape != got.shape or want.size == 0:
        raise ValueError(f"mse of arrays of shape {want.shape} and {got.shape}")
    return float(np.mean((want - got) ** 2))


def report(x: np.ndarray) -> str:
    """The table: a row for each head, one column Accuracy, each cell (implementation, MSE) over the values x."""
    x = np.asarray(x, dtype=np.int8)
    want = np.exp(x.astype(np.float64))
    table = read_table()
    cells = [("DPE-based exp()", "ACAM", mse(want, acam_exp(x))),
             ("DSP/LUT-based exp()", "Lookup Table", mse(want, lut_exp(x, table)))]
    width = max(len(name) for name, _, _ in cells)
    every = np.arange(-128, 128, dtype=np.int8)
    same = np.array_equal(acam_exp(every), lut_exp(every, table))
    lines = [f"MSE against numpy exp, {x.size} random int8 values (seed {SEED}, the same values in each row)", "",
             f"{'':<{width}}  Accuracy"]
    lines += [f"{name:<{width}}  ({impl}, {err:.4g})" for name, impl, err in cells]
    return "\n".join(lines + ["", f"Same output on all 256 int8 inputs: {'yes' if same else 'no'}"])


def main() -> int:
    print(report(np.random.default_rng(SEED).integers(-128, 128, size=N, dtype=np.int8)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
