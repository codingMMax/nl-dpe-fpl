"""data.py — where the DSE's result tables live, and their loader for every script in dse/.

The layout (user, 2026-11-02): every result table names its design, in its folder and in its file name.
  results/new/<table>_results_new.csv   the live tables, the only ones the pipeline writes: the bit-plane RTL, the
                                        crossbar port R bits in and C bits out per cycle (the sweep of 2026-10-23/26)
  results/old/<table>_results_old.csv   the old design: the 40-bit port (5 bytes per cycle each way), the pre-bit-plane
                                        RTL at N_E = 2d on the old logic-only tiles, 12 configs; frozen verbatim copies
                                        of its last committed state (OLD_SOURCES), never written
  results/old/critical_path_old.json    the old simulator's critical path of every old build
  table = attn_vtr | attn_priced | fc_vtr | fc_priced; tablePath(table, design) gives the path. The derived outputs
  (critical_path.json, breakdown.json, adp/, edap/, stages/, ...) stay in results/; criticalPath(design) gives the
  critical paths of a design (the new ones are results/critical_path.json, dse/stage1/config_table.py's).

  attentionRows()   the priced attention builds (SHAPES x CONFIGS, 54 since 2026-10-23), results/new/attn_priced_results_new.csv
                    (dse/stage1/attn_rows.py --vtr)
  fcRows()          the priced FC rows (FC_SHAPES x CONFIGS, 36 since 2026-10-23), results/new/fc_priced_results_new.csv
                    (dse/stage1/fc_rows.py --vtr)

Both come back as the CSV's rows, one dict per row with every value a string; both carry config "RxC", R, C,
T_cycles, passes, the energy terms e_*_pj, clb_count, wc_vtr, mem_blocks, area_total_mwta, area_total_mm2, fmax_mhz,
latency_ns, edap. The workload of an attention row is its `shape`; of an FC row, fcWorkload(row) = "M x K x N".
seedExceptions() names the builds whose Fmax is not the mean of the whole seed set, from the two new VTR tables.
The folder is dse/results/stage1 unless DSE_RESULTS names another one with the same layout (a rehearsal on a scratch copy);
rank.py, breakdown.py and plot_dse.py read and write there. vtr_dse.py writes the new VTR tables under HOME, the
repository's own folder, whatever DSE_RESULTS says.
Usage: python3 dse/stage1/data.py --self-test | --check-old | --extract-old
  --check-old     every file of results/old/ against its git source, byte for byte (exit 1 on any difference)
  --extract-old   writes the missing files of results/old/ from git (never overwrites one), then checks
"""
from __future__ import annotations

import csv
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))                         # run as a script: python3 dse/stage1/data.py --self-test
from dse.space import CONFIGS, FC_SHAPES, SHAPES  # noqa: E402

RESULTS = Path(os.environ.get("DSE_RESULTS") or ROOT / "dse" / "results" / "stage1").resolve()
HOME = (ROOT / "dse" / "results" / "stage1").resolve()          # the repository's own results folder
DESIGNS = ("old", "new")
TABLES = ("attn_vtr", "attn_priced", "fc_vtr", "fc_priced")
# results/old/: each file is the verbatim git blob of the old design's last committed state: the tables at 5287081
# (2026-10-18, priced on the old tiles), the critical paths at 958ce53 (2026-10-18; its tables equal 5287081's). Later
# commits re-price the old VTR counts on the row-parallel tiles (8acf73c, 2026-10-23), then replace them.
OLD_SOURCES = {
    "attn_vtr_results_old.csv": ("5287081", "v3/dse/results/attn_vtr_results.csv"),
    "attn_priced_results_old.csv": ("5287081", "v3/dse/results/attn_priced_results.csv"),
    "fc_vtr_results_old.csv": ("5287081", "v3/dse/results/fc_vtr_results.csv"),
    "fc_priced_results_old.csv": ("5287081", "v3/dse/results/fc_priced_results.csv"),
    "critical_path_old.json": ("958ce53", "v3/dse/results/critical_path.json"),
}
MM2_PER_MWTA = 0.033864e-6          # 1 MWTA = 0.033864 um^2


def tablePath(table: str, design: str = "new", root: Path = RESULTS) -> Path:
    """<root>/<design>/<table>_results_<design>.csv, table one of TABLES, design one of DESIGNS."""
    if table not in TABLES or design not in DESIGNS:
        raise ValueError(f"no table {table!r} of design {design!r} (tables: {', '.join(TABLES)}; designs: "
                         f"{', '.join(DESIGNS)})")
    return root / design / f"{table}_results_{design}.csv"


def criticalPath(design: str, root: Path = RESULTS) -> Path:
    """Every build's critical path of a design: the old one's frozen copy, or the live one config_table.py writes."""
    if design not in DESIGNS:
        raise ValueError(f"no design {design!r} (designs: {', '.join(DESIGNS)})")
    return root / "old" / "critical_path_old.json" if design == "old" else root / "critical_path.json"


ATT_CSV = tablePath("attn_priced")
FC_CSV = tablePath("fc_priced")
OLD_CRITICAL_PATH = criticalPath("old")


def oldArchive(root: Path = HOME, write: bool = False) -> list:
    """Each file of <root>/old/ against its git source (OLD_SOURCES): [(name, rev, source path, the source's sha256,
    state)], state "ok" (equal byte for byte), "missing" or "differs". With write, a missing file is written from its
    source; a differing one is never overwritten."""
    out = []
    for name, (rev, src) in OLD_SOURCES.items():
        r = subprocess.run(["git", "-C", str(ROOT), "show", f"{rev}:{src}"], capture_output=True)
        if r.returncode:
            raise SystemExit(f"git show {rev}:{src}: {r.stderr.decode().strip()}")
        path = root / "old" / name
        if write and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(r.stdout)
        state = "missing" if not path.is_file() else ("ok" if path.read_bytes() == r.stdout else "differs")
        out.append((name, rev, src, hashlib.sha256(r.stdout).hexdigest(), state))
    return out


def _priced(path: Path, n: int, writer: str) -> list:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    priced = sum(bool(r.get("edap")) for r in rows)
    if len(rows) != n or priced != n:
        raise SystemExit(f"{path}: expected {n} priced rows ({writer}), got {priced} priced of {len(rows)}")
    return rows


def attentionRows(path: Path = ATT_CSV) -> list:
    return _priced(path, len(SHAPES) * len(CONFIGS), "dse/stage1/attn_rows.py --vtr")


def fcRows(path: Path = FC_CSV) -> list:
    return _priced(path, len(FC_SHAPES) * len(CONFIGS), "dse/stage1/fc_rows.py --vtr")


def fcWorkload(r: dict) -> str:
    """The FC workload name of a row, M x K x N."""
    return f"{r['M']}x{r['K']}x{r['N']}"


def seedExceptions(folder: Path = RESULTS) -> list:
    """The finished builds whose Fmax is not the mean of the whole seed set (the set: the VTR tables' fmax_s<N>
    columns), from the new VTR tables <folder>/new/{attn,fc}_vtr_results_new.csv: (family, label, the counted seeds,
    {reason: the seeds not counted}), the reasons read from the row's note. A folder without a VTR table has none."""
    out = []
    for fam, table in (("attention", "attn_vtr"), ("fc", "fc_vtr")):
        path = tablePath(table, "new", folder)
        if not path.is_file():
            continue
        with open(path, newline="") as f:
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
    """tablePath: the names, the default design, unknown tables and designs. oldArchive on a scratch root: missing
    without write, written equal to git, a changed file reported and never overwritten. seedExceptions on scratch
    tables: a build on the whole set (in another order), an unfinished one and one whose failed seed lies beyond a
    complete set are not listed; one seed counted with four failures of one reason, grouped; two reasons; a counted
    seed beyond the set (its note line is no failure); an old table is never read; a folder without the attention
    table; a table with a header only."""
    import shutil
    import tempfile
    fails = []
    td = Path(tempfile.mkdtemp(prefix="data_test_", dir=str(ROOT / "work" / "tmp")))
    if tablePath("attn_vtr", "old", td) != td / "old" / "attn_vtr_results_old.csv":
        fails.append(f"tablePath old: {tablePath('attn_vtr', 'old', td)}")
    if tablePath("fc_priced", root=td) != td / "new" / "fc_priced_results_new.csv":
        fails.append(f"tablePath default: {tablePath('fc_priced', root=td)}")
    if (ATT_CSV, FC_CSV) != (tablePath("attn_priced", "new"), tablePath("fc_priced", "new")):
        fails.append(f"ATT_CSV / FC_CSV: {ATT_CSV}, {FC_CSV}")
    if (criticalPath("old", td), criticalPath("new", td)) != (td / "old" / "critical_path_old.json",
                                                              td / "critical_path.json"):
        fails.append(f"criticalPath: {criticalPath('old', td)}, {criticalPath('new', td)}")
    for bad in ("", "mid", "NEW"):
        try:
            criticalPath(bad, td)
            fails.append(f"criticalPath accepted {bad!r}")
        except ValueError:
            pass
    for bad in (("attn", "new"), ("fc_vtr", "mid"), ("fc_vtr", ""), ("", "old"), ("FC_VTR", "new"), ("fc_vtr", "OLD")):
        try:
            tablePath(*bad, root=td)
            fails.append(f"tablePath accepted {bad}")
        except ValueError:
            pass
    arch = td / "arch"
    if {r[4] for r in oldArchive(arch)} != {"missing"} or (arch / "old").exists():
        fails.append("oldArchive without write: not all missing, or it wrote")
    if {r[4] for r in oldArchive(arch, write=True)} != {"ok"}:
        fails.append("oldArchive with write: not all equal to git")
    changed = arch / "old" / "fc_vtr_results_old.csv"
    mod = changed.read_bytes() + b"x"
    changed.write_bytes(mod)
    st = {r[0]: r[4] for r in oldArchive(arch, write=True)}
    if st.pop("fc_vtr_results_old.csv") != "differs" or set(st.values()) != {"ok"} or changed.read_bytes() != mod:
        fails.append("oldArchive: a changed file not reported as differs, or overwritten")
    one, two = td / "one", td / "two"
    for p in (one / "new", one / "old", two / "new"):
        p.mkdir(parents=True)
    head = "R,C,M,K,N,ok,fmax_s11,fmax_s13,fmax_s17,seeds,note\n"
    tablePath("attn_vtr", "old", one).write_text(                # never read: an exception here must not be listed
        "shape," + head + "BERT-Tiny,512,64,,,,1,1,,1,11;17,s13: unroutable at channel width 300\n")
    tablePath("attn_vtr", "new", one).write_text(
        "shape," + head
        + "BERT-Tiny,128,64,,,,1,1,1,1,13;17;11,\n"
        + "DeiT-T,512,256,,,,1,1,,1,11;17;19,s13: killed: signal 9; seeds beyond the set counted: 19\n"
        + "ViT-B/16,256,64,,,,0,,,,,not synthesized\n"
        + "BERT-base,256,128,,,,1,1,1,1,11;13;17,s19: unroutable at channel width 300\n")
    fc_rows = ("512,64,1,2048,256,1,1,,,11,s13: unroutable at channel width 300; s17: unroutable at channel width 300; "
               "s19: unroutable at channel width 300; s23: unroutable at channel width 300\n"
               "64,64,1,512,128,1,1,1,,11;13,\"s17: VPR not finished OK; s19: unroutable at channel width 300; "
               "s23: routed, not counted: the first two to finish\"\n")         # quoted: the note has a comma
    tablePath("fc_vtr", "new", one).write_text(head + fc_rows)
    tablePath("fc_vtr", "new", two).write_text(head)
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


def _old(write: bool) -> int:
    rows = oldArchive(HOME, write)
    for name, rev, src, sha, state in rows:
        print(f"{state:8s} results/old/{name}  <- {rev}:{src}  sha256 {sha[:16]}")
    bad = [r for r in rows if r[4] != "ok"]
    print(f"old results: {len(rows) - len(bad)}/{len(rows)} equal to their git sources" + (" FAIL" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    use = {"--self-test": _selfTest, "--check-old": lambda: _old(False), "--extract-old": lambda: _old(True)}
    if len(sys.argv) != 2 or sys.argv[1] not in use:
        raise SystemExit("usage: python3 dse/stage1/data.py --self-test | --check-old | --extract-old")
    sys.exit(use[sys.argv[1]]())
