#!/usr/bin/env python3
"""fc_rows.py — the FC DSE rows from the FC workload: one row per (shape, config) (dse/stage1/docs/experiment.md §3.1, §4.1, §5).

The four FC shapes (dse/space.py FC_SHAPES, Round 1's GEMVs, M = 1) on the 8 crossbar configs, the P29 used extent.
Each row is sim/legacy/platform/rows.py `fcRow`: the GEMM's cycles, pass count, energy from the Report's counts x the
platform's prices (per term; weight programming apart, as setup), the crossbar count and area; with the VTR metrics
(--vtr: the new FC VTR table, dse/results/stage1/new/fc_vtr_results_new.csv from dse/vtr/vtr_dse.py) also the total area, latency
and EDAP. The v2 snapshot of these rows (its prices, its simulator) is the regression reference of
sim/legacy/tests/testFcRows.py (sim/legacy/tests/ref/dse_v2.csv); this file is the current result. The old design's
rows are frozen in dse/results/stage1/old/ (dse/stage1/data.py).
Usage: python3 dse/stage1/fc_rows.py dse/results/stage1/new/fc_priced_results_new.csv --vtr dse/results/stage1/new/fc_vtr_results_new.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sim"))
from dse.space import CONFIGS, FC_PASS_EXTENT, FC_SHAPES  # noqa: E402
from legacy.platform import area  # noqa: E402
from legacy.platform.platform import Platform  # noqa: E402
from legacy.platform.rows import fcRow  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--vtr", default=None, help="the FC VTR table (vtr_results.csv columns)")
    a = ap.parse_args()
    vtr = area.vtrTable(Path(a.vtr)) if a.vtr else None
    rows = [fcRow(R, C, shape, Platform("nl_dpe", rows=R, cols=C), vtr, passExtent=FC_PASS_EXTENT)
            for (R, C) in CONFIGS for shape in FC_SHAPES]
    missing = [r for r in rows if "fmax_mhz" not in r]
    if vtr is not None and missing:
        raise SystemExit(f"{len(missing)} rows have no VTR metrics, e.g. {missing[0]['config']} "
                         f"{missing[0]['M']}x{missing[0]['K']}x{missing[0]['N']}")
    keys = list(rows[0].keys())
    for r in rows:
        keys += [k for k in r if k not in keys]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"fc_rows: {len(rows)} rows -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
