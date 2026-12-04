#!/usr/bin/env python3
"""attn_phases.py — an attention head's cycles as three phases that follow one another (experiment.md §4.4; user,
2026-11-02: "the total latency is fill + num of query tiles * cycles per query tile + drain").

- fill: from the head's start to the first QK^T job; the first query tile's S = min(n, I) tokens are projected first;
- the query tiles: from the first QK^T job's start to the last one's end; R_b = n/S query tiles of B = n/B_kv key
  blocks, one QK^T job per key block; cycles per query tile = that span / R_b;
- drain: from the last QK^T job's end to done: the last key block's softmax, PV and rescale, then the output.

Every build of a design's priced attention table runs on the simulator at the row's own mapping (n, d_model, d, R, C,
B_kv, N_E, N_EP, N_EXP, N_OC, P_PROJ), its T checked against the row's T_cycles. The new design runs this tree's
simulator; the old one (the 40-bit port) the simulator at OLD_SIM_REV (the old critical paths' commit, data.py),
written from git (git archive) into work/sim_<rev>/ on every run (its package is still named simulator; this tree's
is sim/legacy). One process measures one design.
Writes results/attn_phases_<design>.json (a derived output: in results/, as the layout of 2026-11-02 keeps results/new/
and results/old/ for the tables); load() reads one back, checked against the priced table.
Usage: python3 dse/stage1/attn_phases.py --write new|old | --check new|old | --self-test
"""
from __future__ import annotations

import csv
import io
import importlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sim"))                            # the package legacy, the new design's simulator
from dse.stage1 import data  # noqa: E402

OLD_SIM_REV = data.OLD_SOURCES["critical_path_old.json"][0]      # 958ce53: the 40-bit port's last simulator
USAGE = "usage: python3 dse/stage1/attn_phases.py --write new|old | --check new|old | --self-test"


def phasesOf(jobs: list, t0: int, done: int, queryTiles: int, keyBlocks: int) -> dict:
    """The three phases from the QK^T jobs' (start, end) cycles, the head's start t0 and its done: the fill, the query
    tiles' cycles and the drain, which add up to T = done - t0. One job per query tile and key block."""
    if queryTiles < 1 or keyBlocks < 1:
        raise ValueError(f"query tiles {queryTiles} and key blocks {keyBlocks} must be >= 1")
    if len(jobs) != queryTiles * keyBlocks:
        raise ValueError(f"{len(jobs)} QK^T jobs, not query tiles x key blocks = {queryTiles} x {keyBlocks}")
    if done <= t0:
        raise ValueError(f"done {done} is not after the start {t0}")
    for a, b in jobs:
        if not t0 <= a <= b <= done:
            raise ValueError(f"a QK^T job ({a}, {b}) outside the head's run ({t0}, {done})")
    first, last = min(a for a, _ in jobs), max(b for _, b in jobs)
    return dict(T=done - t0, fill=first - t0, queryTilesCycles=last - first, drain=done - last)


def pricedRows(design: str) -> list:
    with open(data.tablePath("attn_priced", design), newline="") as f:
        return list(csv.DictReader(f))


def path(design: str) -> Path:
    """results/attn_phases_<design>.json: a derived output, so in results/ (the layout of 2026-11-02: results/new/ holds
    only the live tables, results/old/ only git's verbatim copies)."""
    if design not in data.DESIGNS:
        raise ValueError(f"no design {design!r}")
    return data.RESULTS / f"attn_phases_{design}.json"


def measure(row: dict, pkg: str = "legacy") -> dict:
    """One build of a priced attention table, on the simulator package `pkg` on sys.path, at the row's own mapping."""
    run = importlib.import_module(f"{pkg}.core.engine").run
    heads = importlib.import_module(f"{pkg}.models.attentionHead")
    attentionHead, headParams = heads.attentionHead, heads.headParams
    n, dm, d, R, C = (int(row[k]) for k in ("n", "d_model", "d", "R", "C"))
    hp = headParams(n, dm, d, R, C, BKV=int(row["B_kv"]), N_E=int(row["N_E"]), N_EP=int(row["N_EP"]),
                    N_EXP=int(row["N_EXP"]), N_OC=int(row["N_OC"]), P_PROJ=int(row["P_PROJ"]))
    name = f"{row['shape']} {row['config']}"
    if hp.RB != int(row["R_b"]):
        raise ValueError(f"{name}: {hp.RB} query tiles, the priced row has R_b = {row['R_b']}")
    g, parts = attentionHead(hp, withValues=False)
    rep = run(g)
    ctrl = parts["ctrl"]
    jobs = [(int(s.tStart), int(s.tDone)) for s in rep.steps["qk"] if s.process == "jobs"]
    ph = phasesOf(jobs, int(ctrl.tStart), int(ctrl.done), hp.RB, hp.B)
    if ph["T"] != int(row["T_cycles"]):
        raise ValueError(f"{name}: T = {ph['T']}, the priced row's T_cycles = {row['T_cycles']}")
    return dict(shape=row["shape"], config=row["config"], n=n, d=d, I=hp.I, S=hp.S, queryTiles=hp.RB,
                keyBlocks=hp.B, **ph)


def simulatorRoot(design: str) -> tuple:
    """(folder, package) of the design's simulator: this tree's sim/legacy for the new design; for the old, the
    package simulator at OLD_SIM_REV written from git into work/sim_<rev>/v3/ (its files rewritten on every call)."""
    if design == "new":
        return ROOT / "sim", "legacy"
    if design != "old":
        raise ValueError(f"no design {design!r}")
    out = ROOT / "work" / f"sim_{OLD_SIM_REV}"
    tar = subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar", OLD_SIM_REV, "v3/simulator"],
                         capture_output=True, check=True).stdout
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(out, filter="data")
    return out / "v3", "simulator"


def compute(design: str) -> dict:
    """Every build of the design's priced attention table measured: {design, simulator, rows}."""
    root, pkg = simulatorRoot(design)
    root = root.resolve()
    have = sys.modules.get(pkg)
    if have is not None and Path(list(have.__path__)[0]).resolve().parent != root:
        raise RuntimeError(f"the package {pkg} is already loaded from {list(have.__path__)[0]}: one design per process")
    sys.path.insert(0, str(root))
    return dict(design=design, simulator="this tree" if design == "new" else OLD_SIM_REV,
                rows=[measure(r, pkg) for r in pricedRows(design)])


def load(design: str, file: Path | None = None, priced: list | None = None) -> dict:
    """{(shape, config): row} of a design's phases file, each row checked against its priced row: its phases add up
    to T, T is the row's T_cycles, its S is min(n, I), its query tiles n / S (the row's R_b), its key blocks n / B_kv;
    the builds are the priced table's, each once."""
    file = Path(file or path(design))
    priced = pricedRows(design) if priced is None else priced
    doc = json.loads(file.read_text())
    if doc.get("design") != design:
        raise ValueError(f"{file.name}: the phases of design {doc.get('design')!r}, not {design!r}")
    pr = {(r["shape"], r["config"]): r for r in priced}
    out = {}
    for r in doc["rows"]:
        key = (r["shape"], r["config"])
        name = f"{design} {key[0]} {key[1]}"
        if key in out:
            raise ValueError(f"{name} is twice in {file.name}")
        if key not in pr:
            raise ValueError(f"{name} is not in the priced table")
        p = pr[key]
        n, I, bkv = int(p["n"]), min(int(p["R"]), int(p["C"])), int(p["B_kv"])
        if min(r["fill"], r["queryTilesCycles"], r["drain"]) < 0:
            raise ValueError(f"{name}: a negative phase")
        if r["fill"] + r["queryTilesCycles"] + r["drain"] != r["T"]:
            raise ValueError(f"{name}: fill + query tiles + drain do not add up to T")
        if r["T"] != int(p["T_cycles"]):
            raise ValueError(f"{name}: T = {r['T']}, the priced row's T_cycles = {p['T_cycles']}")
        if (r["n"], r["I"], r["S"]) != (n, I, min(n, I)) or r["queryTiles"] * r["S"] != n or \
                r["queryTiles"] != int(p["R_b"]):
            raise ValueError(f"{name}: {r['queryTiles']} query tiles of S = {r['S']}, not n / min(n, I) = R_b")
        if r["keyBlocks"] * bkv != n:
            raise ValueError(f"{name}: {r['keyBlocks']} key blocks, not n / B_kv")
        out[key] = r
    missing = sorted(set(pr) - set(out))
    if missing:
        raise ValueError(f"{design}: no phases for {len(missing)} builds, {missing[:3]}")
    return out


def _selfTest() -> None:
    ok = 0

    def rejects(fn, *args, why: str = "") -> None:
        nonlocal ok
        try:
            fn(*args)
        except ValueError as e:
            if why not in str(e):
                raise AssertionError(f"{fn.__name__} rejected for another reason: {e}")
            ok += 1
        else:
            raise AssertionError(f"{fn.__name__} accepted {args}")

    # 1 phasesOf by hand: start 100, done 400, 2 query tiles x 2 key blocks, the jobs overlapping and out of order;
    #   the boundaries (a job from the start to done: fill 0, drain 0); a job short, one too many (a duplicate), a job
    #   ending before it starts, starting before the head, ending after done; done not after the start; no tile
    jobs = [(240, 300), (150, 200), (290, 330), (180, 260)]
    assert phasesOf(jobs, 100, 400, 2, 2) == dict(T=300, fill=50, queryTilesCycles=180, drain=70); ok += 1
    assert phasesOf([(0, 10)], 0, 10, 1, 1) == dict(T=10, fill=0, queryTilesCycles=10, drain=0); ok += 1
    rejects(phasesOf, jobs[:3], 100, 400, 2, 2, why="QK^T jobs")
    rejects(phasesOf, jobs + jobs[:1], 100, 400, 2, 2, why="QK^T jobs")
    rejects(phasesOf, [(250, 240)] + jobs[1:], 100, 400, 2, 2, why="outside")
    rejects(phasesOf, [(99, 200)] + jobs[1:], 100, 400, 2, 2, why="outside")
    rejects(phasesOf, [(240, 401)] + jobs[1:], 100, 400, 2, 2, why="outside")
    rejects(phasesOf, jobs, 100, 100, 2, 2, why="not after")
    rejects(phasesOf, [], 100, 400, 0, 2, why=">= 1")
    rejects(phasesOf, [], 100, 400, 2, 0, why=">= 1")
    # 2 the stored files: every build of both designs (load checks them against the priced tables); by hand, the new
    #   ViT-B/16 at 128x64 (4 query tiles, 689 + 11,530 + 335 = 12,554) and the old at 512x256 (1 tile, 28,468 +
    #   13,674 + 3,110 = 45,252); the tiling is the same in both designs
    st = {d: load(d) for d in data.DESIGNS}
    assert all(len(st[d]) == len(pricedRows(d)) for d in data.DESIGNS); ok += 1
    v = st["new"][("ViT-B/16", "128x64")]
    assert (v["S"], v["queryTiles"], v["keyBlocks"], v["fill"], v["queryTilesCycles"], v["drain"], v["T"]) == \
        (64, 4, 16, 689, 11530, 335, 12554); ok += 1
    o = st["old"][("ViT-B/16", "512x256")]
    assert (o["S"], o["queryTiles"], o["keyBlocks"], o["fill"], o["queryTilesCycles"], o["drain"], o["T"]) == \
        (256, 1, 16, 28468, 13674, 3110, 45252); ok += 1
    assert all((st["old"][k]["S"], st["old"][k]["queryTiles"], st["old"][k]["keyBlocks"]) ==
               (r["S"], r["queryTiles"], r["keyBlocks"]) for k, r in st["new"].items() if k in st["old"]); ok += 1
    # 3 load rejects a defective file: a phase off by one, T off the priced row (the phases still adding up), a
    #   build missing, a build twice, a build not in the table, query tiles not n / S, key blocks not n / B_kv, a
    #   negative fill, the other design's file
    good = json.loads(path("new").read_text())
    tmp = ROOT / "work" / "tmp" / "attn_phases_test.json"

    def bad(change, why: str) -> None:
        doc = json.loads(json.dumps(good))
        change(doc)
        tmp.write_text(json.dumps(doc))
        rejects(load, "new", tmp, why=why)

    bad(lambda d: d["rows"][0].update(drain=d["rows"][0]["drain"] + 1), "add up")
    bad(lambda d: d["rows"][0].update(drain=d["rows"][0]["drain"] + 1, T=d["rows"][0]["T"] + 1), "T_cycles")
    bad(lambda d: d["rows"].pop(5), "no phases")
    bad(lambda d: d["rows"].append(d["rows"][3]), "twice")
    bad(lambda d: d["rows"][2].update(config="1024x64"), "not in the priced table")
    bad(lambda d: d["rows"][1].update(queryTiles=d["rows"][1]["queryTiles"] * 2), "query tiles")
    bad(lambda d: d["rows"][1].update(keyBlocks=d["rows"][1]["keyBlocks"] + 1), "key blocks")
    bad(lambda d: d["rows"][4].update(fill=-1, queryTilesCycles=d["rows"][4]["queryTilesCycles"]
                                      + d["rows"][4]["fill"] + 1), "negative")
    bad(lambda d: d.update(design="old"), "design")
    tmp.unlink()
    # 4 measure on this tree's simulator: two builds equal to the stored rows (the largest head at 128x64, the smallest
    #   at 64x64); a priced row with another T_cycles or R_b is rejected
    pr = {(r["shape"], r["config"]): r for r in pricedRows("new")}
    sys.path.insert(0, str(ROOT))
    for k in (("ViT-B/16", "128x64"), ("JetFormer-150P", "64x64")):
        assert measure(pr[k]) == st["new"][k], k; ok += 1
    rejects(measure, dict(pr[("ViT-B/16", "128x64")], T_cycles="12555"), why="T_cycles")
    rejects(measure, dict(pr[("ViT-B/16", "128x64")], R_b="2"), why="R_b")
    rejects(path, "mid", why="no design")
    print(f"attn_phases self-test: ALL PASS ({ok} checks)")


def main() -> int:
    a = sys.argv[1:]
    if a == ["--self-test"]:
        _selfTest()
        return 0
    if len(a) != 2 or a[0] not in ("--write", "--check") or a[1] not in data.DESIGNS:
        raise SystemExit(USAGE)
    doc = compute(a[1])
    text = json.dumps(doc, indent=1) + "\n"
    f = path(a[1])
    if a[0] == "--write":
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
        load(a[1])
        print(f"wrote {f}: {len(doc['rows'])} builds, T equal to the priced table's T_cycles on every one")
        return 0
    same = f.is_file() and f.read_text() == text
    print(f"{f}: {'equal to' if same else 'DIFFERS from'} a fresh measurement ({len(doc['rows'])} builds)")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
