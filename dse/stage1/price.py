#!/usr/bin/env python3
"""price.py — the 90 DSE builds priced by the simulator in sim/ (kernel.py, schedule.py), beside the frozen tables.

The frozen priced tables in dse/results/stage1/new/ came from the legacy simulator (sim/legacy/, run_all.sh). This script
prices the same builds with sim/: for every row of the two priced tables it recomputes the cycles (T_cycles) and the
energy (e_total_pj) from the row's shape, config and mapping, keeps VTR's Fmax and the area as they are, and derives the
latency (ns) and the EDAP again. It writes the result in the layout of dse/results/stage1/ (<out>/new/*_priced_results_new.csv,
plus copies of breakdown.json and critical_path.json, which sim/ does not produce), so rank.py and plot_dse.py run on
it with DSE_RESULTS=<out>. It prints, per family, the cycles and energy against the frozen tables.

The head is the eleven-stage schedule of sim/README.md (store-and-forward hand-off: no kernel defines first_out / tail
yet); an FC row is one GEMM of M = 1 tokens. The area has no model in sim/ yet, so each row keeps the frozen one (VPR's
counts x the tile rule, by the legacy simulator); the per-term energy columns (e_pass_pj, ...) also stay the legacy's
and only e_total_pj is sim/'s. The column `simulator` says which one priced the row.

Usage: python3 dse/stage1/price.py [--out DIR]      DIR defaults to work/smoke/results
       python3 dse/stage1/price.py --self-test
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sim"))
from core import Core  # noqa: E402
from dse.stage1 import data  # noqa: E402
from kernel import DIMM, GEMM, Rescale, Softmax  # noqa: E402
from schedule import Delay, Schedule, Stage  # noqa: E402

COPIED = ("breakdown.json", "critical_path.json")          # the legacy's stage splits: rank.py's neighbours read them


def head(core: Core, n: int, dm: int, d: int, R_b: int, N_E: int, N_EP: int, N_EXP: int, N_OC: int, B_kv: int) -> list:
    """The stages of one attention head (sim/README.md): the Q, K, V projections token by token, their LOG
    conversions, then per (run, key block) job QK^T, the softmax, PV and the rescale, and one epilogue per run."""
    S, B = n // R_b, n // B_kv
    jobs = R_b * B
    proj, conv = GEMM(core, dm, d), GEMM(core, d, d, mode="log")
    qk, sm = DIMM(core, S, d, B_kv, N_E, requantize=True), Softmax(core, S, n, B_kv, N_EXP)
    pv, rs = DIMM(core, S, B_kv, d, N_EP), Rescale(core, S, d, n, B_kv, N_OC)
    lq = lambda j: (j // B + 1) * S - 1                              # noqa: E731  the run's last query token
    lk = lambda j: (j % B + 1) * B_kv - 1                            # noqa: E731  the block's last key
    return [Stage("q", proj, n), Stage("k", proj, n), Stage("v", proj, n),
            Stage("log_q", conv, n, lambda t: [("q", t)]), Stage("log_k", conv, n, lambda t: [("k", t)]),
            Stage("log_v", conv, n, lambda t: [("v", t)]),
            Stage("qk", qk, jobs, lambda j: [("log_q", lq(j)), ("log_k", lk(j))]),
            Stage("softmax", sm, jobs, lambda j: [("qk", j)]),
            Stage("pv", pv, jobs, lambda j: [("softmax", j), ("log_v", lk(j))]),
            Stage("rescale", rs, jobs, lambda j: [("pv", j)]),
            Stage("epilogue", Delay(rs.epilogue), R_b, lambda q: [("rescale", (q + 1) * B - 1)])]


def priceAttention(row: dict) -> tuple:
    """(T_cycles, e_total_pj) of a priced attention row's build and mapping."""
    g = lambda k: int(row[k])                                        # noqa: E731
    core = Core("nl_dpe", rows=g("R"), cols=g("C"))
    s = Schedule(head(core, g("n"), g("d_model"), g("d"), g("R_b"), g("N_E"), g("N_EP"), g("N_EXP"), g("N_OC"),
                      g("B_kv")))
    return s.T, s.energy_pj["total"]


def priceFc(row: dict) -> tuple:
    """(T_cycles, e_total_pj) of a priced FC row: one GEMM of M tokens."""
    g = lambda k: int(row[k])                                        # noqa: E731
    k = GEMM(Core("nl_dpe", rows=g("R"), cols=g("C")), g("K"), g("N"))
    return k.cycles(g("M")), k.energy_pj(g("M"))["total"]


def reprice(rows: list, price) -> list:
    """The rows with sim/'s cycles and energy, the latency and the EDAP derived again; VTR's Fmax and the area kept."""
    out = []
    for r in rows:
        fmax, area = float(r["fmax_mhz"]), float(r["area_total_mm2"])
        if not fmax > 0 or not area > 0:
            raise ValueError(f"{r.get('shape') or r.get('K')}@{r['config']}: fmax {fmax} MHz, area {area} mm2")
        T, E = price(r)
        lat = T / fmax * 1000.0
        out.append(dict(r, T_cycles=T, e_total_pj=E, latency_ns=lat, edap=E * lat * area, simulator="sim"))
    return out


def compare(frozen: list, priced: list, key) -> str:
    """Per family: how sim/'s cycles and energy stand against the frozen table, as ranges of the ratio minus 1."""
    ref = {key(r): r for r in frozen}
    dT = [r["T_cycles"] / float(ref[key(r)]["T_cycles"]) - 1 for r in priced]
    dE = [r["e_total_pj"] / float(ref[key(r)]["e_total_pj"]) - 1 for r in priced]
    return (f"{len(priced)} builds: cycles sim/legacy - 1 in [{min(dT):+.1%}, {max(dT):+.1%}], "
            f"energy in [{min(dE):+.1%}, {max(dE):+.1%}]")


def write(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(out: Path) -> list:
    """Price both families into out/ (the layout of dse/results/stage1/); the lines printed."""
    lines = []
    for table, price, key, name in (("attn_priced", priceAttention, lambda r: (r["shape"], r["config"]), "attention"),
                                    ("fc_priced", priceFc, lambda r: (r["K"], r["N"], r["config"]), "FC")):
        frozen = data.attentionRows() if table == "attn_priced" else data.fcRows()
        priced = reprice(frozen, price)
        write(out / data.tablePath(table, "new").relative_to(data.RESULTS), priced)
        lines.append(f"  {name:<9} {compare(frozen, priced, key)}")
    for name in COPIED:
        shutil.copy(data.RESULTS / name, out / name)
    for d in ("adp", "edap"):
        (out / d).mkdir(exist_ok=True)
    lines.append(f"  -> {out} (run rank.py and plot_dse.py on it with DSE_RESULTS={out})")
    return lines


def selfTest() -> int:
    fc = data.fcRows()
    one = next(r for r in fc if r["config"] == "128x64" and r["K"] == "512" and r["N"] == "128")
    T, E = priceFc(one)
    assert T == 18 + 2, (T, "one pass of 18 cycles plus a 4-input adder tree of 2 levels at V = 4")      # K 512 / R 128
    assert E > 0
    rows = reprice([one], priceFc)
    r = rows[0]
    assert r["T_cycles"] == T and r["e_total_pj"] == E and r["simulator"] == "sim"
    assert abs(r["latency_ns"] - T / float(one["fmax_mhz"]) * 1000.0) < 1e-9
    assert abs(r["edap"] - E * r["latency_ns"] * float(one["area_total_mm2"])) < 1e-6
    for bad in (dict(one, fmax_mhz="0"), dict(one, area_total_mm2="-1")):
        try:
            reprice([bad], priceFc)
            raise AssertionError("a row with no Fmax or area was priced")
        except ValueError:
            pass
    att = data.attentionRows()
    small = next(r for r in att if r["shape"] == "JetFormer-150P" and r["config"] == "64x64")
    T, E = priceAttention(small)
    assert T == 896 and E > 0, (T, "JetFormer-150P at 64x64 on the store-and-forward head")
    assert priceAttention(small) == (T, E), "deterministic"
    n = compare([one], rows, lambda r: (r["K"], r["N"], r["config"]))
    assert "1 builds" in n and "[+0.0%, +0.0%]" in n, n
    print("price self-test: ALL PASS (9 checks)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "work" / "smoke" / "results"))
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return selfTest()
    out = Path(a.out).resolve()
    print("the 90 builds priced by sim/ against the frozen tables (the legacy simulator):")
    for line in run(out):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
