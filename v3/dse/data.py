"""data.py — the DSE's two priced tables, loaded the same way by every script in dse/:

  attentionRows()   the priced attention builds (SHAPES x CONFIGS, 54 since 2026-10-23), dse/results/attn_priced_results.csv
                    (dse/attn_rows.py --vtr)
  fcRows()          the priced FC rows (FC_SHAPES x CONFIGS, 36 since 2026-10-23), dse/results/fc_priced_results.csv
                    (dse/fc_rows.py --vtr)

Both come back as the CSV's rows, one dict per row with every value a string; both carry config "RxC", R, C,
T_cycles, passes, the energy terms e_*_pj, clb_count, wc_vtr, mem_blocks, area_total_mwta, area_total_mm2, fmax_mhz,
latency_ns, edap. The workload of an attention row is its `shape`; of an FC row, fcWorkload(row) = "M x K x N".
seedExceptions() names the builds whose Fmax is not the mean of the whole seed set, from the two VTR tables.
The folder is dse/results unless DSE_RESULTS names another one with the same layout (dse/projection.py's
dse/results/projection); rank.py, breakdown.py and plot_dse.py read and write there.
"""
from __future__ import annotations

import csv
import os
import re
import sys
from pathlib import Path

V3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V3))                         # run as a script: python3 v3/dse/data.py --self-test
from dse.space import CONFIGS, FC_SHAPES, SHAPES  # noqa: E402

RESULTS = Path(os.environ.get("DSE_RESULTS") or V3 / "dse" / "results").resolve()
ATT_CSV = RESULTS / "attn_priced_results.csv"
FC_CSV = RESULTS / "fc_priced_results.csv"
MM2_PER_MWTA = 0.033864e-6          # 1 MWTA = 0.033864 um^2


def _priced(path: Path, n: int, writer: str) -> list:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    priced = sum(bool(r.get("edap")) for r in rows)
    if len(rows) != n or priced != n:
        raise SystemExit(f"{path}: expected {n} priced rows ({writer}), got {priced} priced of {len(rows)}")
    return rows


def attentionRows(path: Path = ATT_CSV) -> list:
    return _priced(path, len(SHAPES) * len(CONFIGS), "dse/attn_rows.py --vtr")


def fcRows(path: Path = FC_CSV) -> list:
    return _priced(path, len(FC_SHAPES) * len(CONFIGS), "dse/fc_rows.py --vtr")


def fcWorkload(r: dict) -> str:
    """The FC workload name of a row, M x K x N."""
    return f"{r['M']}x{r['K']}x{r['N']}"


def seedExceptions(folder: Path = RESULTS) -> list:
    """The finished builds whose Fmax is not the mean of the whole seed set (the set: the VTR tables' fmax_s<N>
    columns), from <folder>/{attn,fc}_vtr_results.csv: (family, label, the counted seeds, {reason: the seeds not
    counted}), the reasons read from the row's note. A folder without a VTR table (a projection) has none from it."""
    out = []
    for fam, name in (("attention", "attn_vtr_results.csv"), ("fc", "fc_vtr_results.csv")):
        if not (folder / name).is_file():
            continue
        with open(folder / name, newline="") as f:
            rd = csv.DictReader(f)
            full = {c[len("fmax_s"):] for c in rd.fieldnames or () if c.startswith("fmax_s")}
            for r in rd:
                got = [s for s in r["seeds"].split(";") if s]
                if r["ok"] != "1" or set(got) == full:
                    continue
                why: dict = {}
                for s, reason in re.findall(r"\bs(\d+): ([^;]+)", r["note"]):
                    if s not in got:
                        why.setdefault(reason.strip(), []).append(s)
                label = r["shape"] if fam == "attention" else f"FC {r['M']} × {r['K']} × {r['N']}"
                out.append((fam, f"{label} at {r['R']} × {r['C']}", got, why))
    return out


def _selfTest() -> int:
    """seedExceptions on scratch tables: a build on the whole set (in another order), an unfinished one and one whose
    failed seed lies beyond a complete set are not listed; one seed counted with four failures of one reason, grouped;
    two reasons; a counted seed beyond the set (its note line is no failure); a folder without the attention table; a
    table with a header only."""
    import shutil
    import tempfile
    fails = []
    td = Path(tempfile.mkdtemp(prefix="data_test_", dir=str(V3 / "work" / "tmp")))
    one, two = td / "one", td / "two"
    one.mkdir(), two.mkdir()
    head = "R,C,M,K,N,ok,fmax_s11,fmax_s13,fmax_s17,seeds,note\n"
    (one / "attn_vtr_results.csv").write_text(
        "shape," + head
        + "BERT-Tiny,128,64,,,,1,1,1,1,13;17;11,\n"
        + "DeiT-T,512,256,,,,1,1,,1,11;17;19,s13: killed: signal 9; seeds beyond the set counted: 19\n"
        + "ViT-B/16,256,64,,,,0,,,,,not synthesized\n"
        + "BERT-base,256,128,,,,1,1,1,1,11;13;17,s19: unroutable at channel width 300\n")
    fc_rows = ("512,64,1,2048,256,1,1,,,11,s13: unroutable at channel width 300; s17: unroutable at channel width 300; "
               "s19: unroutable at channel width 300; s23: unroutable at channel width 300\n"
               "64,64,1,512,128,1,1,1,,11;13,\"s17: VPR not finished OK; s19: unroutable at channel width 300; "
               "s23: routed, not counted: the first two to finish\"\n")         # quoted: the note has a comma
    (one / "fc_vtr_results.csv").write_text(head + fc_rows)
    (two / "fc_vtr_results.csv").write_text(head)
    uw = "unroutable at channel width 300"
    want = [("attention", "DeiT-T at 512 × 256", ["11", "17", "19"], {"killed: signal 9": ["13"]}),
            ("fc", "FC 1 × 2048 × 256 at 512 × 64", ["11"], {uw: ["13", "17", "19", "23"]}),
            ("fc", "FC 1 × 512 × 128 at 64 × 64", ["11", "13"], {"VPR not finished OK": ["17"], uw: ["19"],
                                                            "routed, not counted: the first two to finish": ["23"]})]
    if seedExceptions(one) != want:
        fails.append(f"seedExceptions: {seedExceptions(one)}")
    if seedExceptions(two) != []:
        fails.append(f"a header-only FC table and no attention table: {seedExceptions(two)}")
    shutil.rmtree(td, ignore_errors=True)
    print(f"data self-test: {'ALL PASS' if not fails else 'FAIL'}" + "".join(f"\n  {f}" for f in fails))
    return 0 if not fails else 1


if __name__ == "__main__":
    if sys.argv[1:] != ["--self-test"]:
        raise SystemExit("usage: python3 v3/dse/data.py --self-test")
    sys.exit(_selfTest())
