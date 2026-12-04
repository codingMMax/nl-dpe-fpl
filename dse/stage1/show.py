#!/usr/bin/env python3
"""show.py — the DSE's rankings as terminal tables, from a results folder's JSON files (rank.py's output).

Per family (FC, attention) the configs by ADP: the normalized area, latency, energy and ADP scores (G_A, G_D, G_E,
G_ADP; the worst config is 1, lower is better) and whether the config is on the latency-vs-area Pareto front. Then the
cross-family view: (G_ADP in FC, G_ADP in attention), the distance d from the origin and the front; then the EDAP ranks.
With --against, a second folder's numbers stand beside the first's (for example the legacy simulator's frozen results
against the ones sim/ priced): the config order is the first folder's.

Usage: python3 dse/stage1/show.py [RESULTS] [--against RESULTS2]      RESULTS defaults to dse/results/stage1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = (("fc", "FC"), ("attention", "attention"))


def load(folder: Path) -> dict:
    la = json.loads((folder / "adp" / "latency_area.json").read_text())
    edap = {f: json.loads((folder / "edap" / f"ranking_{f}.json").read_text()) for f in ("fc", "attention", "cross")}
    return dict(la=la, edap=edap)


def familyRows(d: dict, fam: str) -> dict:
    """config -> {G_A, G_D, G_E, G_ADP, front, EDAP rank, G_EDAP}"""
    cross = {r["config"]: r for r in d["la"]["adp"]["cross"]["configs"]}
    key = "G_FC" if fam == "fc" else "G_ATT"
    rows = {}
    for r in d["la"][fam]["configs"]:
        rows[r["config"]] = dict(G_A=r["G_A"], G_D=r["G_D"], G_E=r["G_E"], G_ADP=cross[r["config"]][key],
                                 front="front" if r["front"] else "")
    for r in d["edap"][fam]["configs"]:
        rows[r["config"]].update(EDAP_rank=r["rank"], G_EDAP=r["G_EDAP"])
    return rows


def crossRows(d: dict) -> dict:
    rows = {r["config"]: dict(G_FC=r["G_FC"], G_ATT=r["G_ATT"], d=r["d"], front="front" if r["front"] else "")
            for r in d["la"]["adp"]["cross"]["configs"]}
    for r in d["edap"]["cross"]["configs"]:
        rows[r["config"]]["EDAP_rank"] = r["rank"]
    return rows


def table(title: str, rows: dict, other: dict | None, cols: list, order: str) -> str:
    """One table: the configs in `rows` sorted by `order`; with `other`, each numeric cell is 'a | b'."""
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)   # noqa: E731
    cell = lambda c, k: fmt(rows[c].get(k, "")) + (f" | {fmt(other[c].get(k, ''))}" if other else "")  # noqa: E731
    configs = sorted(rows, key=lambda c: rows[c][order])
    head = ["config"] + cols
    body = [[c] + [cell(c, k) for k in cols] for c in configs]
    widths = [max(len(r[i]) for r in [head] + body) for i in range(len(head))]
    line = lambda r: "  ".join(x.ljust(w) if i == 0 else x.rjust(w) for i, (x, w) in enumerate(zip(r, widths)))  # noqa
    return "\n".join([title, line(head), line(["-" * w for w in widths])] + [line(r) for r in body])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", nargs="?", default=str(ROOT / "dse" / "results" / "stage1"))
    ap.add_argument("--against", default=None, help="a second results folder, its numbers after a '|'")
    a = ap.parse_args()
    first = load(Path(a.results))
    second = load(Path(a.against)) if a.against else None
    note = f" ({Path(a.results).name}" + (f" | {a.against}" if second else "") + "; lower is better, worst = 1)"
    out = []
    for fam, name in FAMILIES:
        out.append(table(f"{name} by ADP{note}", familyRows(first, fam), familyRows(second, fam) if second else None,
                         ["G_A", "G_D", "G_E", "G_ADP", "front", "EDAP_rank"], "G_ADP"))
    out.append(table(f"across the families, by the distance d from the origin{note}", crossRows(first),
                     crossRows(second) if second else None, ["G_FC", "G_ATT", "d", "front", "EDAP_rank"], "d"))
    print("\n\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
