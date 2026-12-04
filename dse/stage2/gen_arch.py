#!/usr/bin/env python3
"""gen_arch.py — the 26 FPGA files of DSE stage 2 (dse/stage2/PLAN.md "Fixed inputs" and step 1) in dse/stage2/arch/:
original.xml and, for each of the five tiles, <R>x<C>_<level>.xml at the levels 5-25 %; with their table,
dse/results/stage2/fpga_table.csv.

A file is stage 1's arch XML of the tile (dse/vtr/arch/nl_dpe_<R>x<C>_auto.xml) with only its <layout> block replaced
by one fixed layout, "stage2", of GRID x GRID: the I/O edge, the empty corners, a CLB fill, one <col> per DSP column
and per memory column (each over an EMPTY column, so the cells its blocks cannot fill stay empty) and one per DPE band.
original.xml is the first tile's file with no band.

The column rule (PLAN.md), in integers: at level L % a tile W columns wide takes n_D = round(20 L) DSP columns and
n_M = round(20 L) memory columns, each as a band with the W - 1 CLB columns to its right, and
n_C = round((round(275 L) - (W - 1)(n_D + n_M)) / W) bands of W CLB columns, round() rounding half up. The bands go
one at a time (DSP, memory, CLB), each to the free slot of its kind whose centre is farthest from every earlier band's
centre and from both edges of the interior; a tie goes to the slot nearest the chip's centre, then the leftmost. A
level keeps the bands of the level before and adds its own.

  (no option)   writes the 26 XMLs and the table, then checks them as --check does
  --check       the staged files and the table equal the generator's output byte for byte, none missing or extra; and
                each XML's grid, built by VPR's layout rules (gridCounts), has its row's DPE tiles, CLBs, DSPs, memory
                blocks, I/O pads and empty cells, with its bands and columns where the row says
  --self-test   the rounding, the band counts and the placement by hand; every level of every tile against PLAN.md's
                numbers; each level keeps the one before, no band touches another; the grid rules by hand; the five
                stage-1 XMLs are one FPGA apart from the DPE tile; planted faults
Usage: python3 dse/stage2/gen_arch.py [--check | --self-test]
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dse.space import CONFIGS  # noqa: E402
from dse.stage2.space import DSP_START, GRID, LEVELS, MEM_START, PERIOD, TILES  # noqa: E402

BASE_DIR = ROOT / "dse" / "vtr" / "arch"                # stage 1's arch XMLs, one per crossbar size
ARCH_DIR = ROOT / "dse" / "stage2" / "arch"
TABLE = ROOT / "dse" / "results" / "stage2" / "fpga_table.csv"
LAYOUT = "stage2"                                       # the fixed layout's name (VPR: --device stage2)
ORIGINAL = "original.xml"
TYPE = {"dsp": "dsp_top", "mem": "memory", "clb": "clb"}        # a column kind's tile in the XML
# the template's priorities; EMPTY sits between the fill and the columns, as in VTR's flagship architecture
PRIORITY = {"fill": 10, "EMPTY": 19, "column": 20, "wc": 22, "io": 101, "corners": 102}
FIELDS = ["file", "tile", "level", "W", "H", "bands", "dsp_bands", "mem_bands", "clb_bands", "dpe_tiles",
          "dpe_share_pct", "clb", "dsp", "mem", "io", "clb_removed_pct", "dsp_removed_pct", "mem_removed_pct",
          "band_starts"]
LAYOUT_RE = re.compile(r"[ \t]*<layout>.*?</layout>", re.S)
LOWEST = -10 ** 9                                       # the priority of a cell emptied by a removed block


def roundHalfUp(num: int, den: int) -> int:
    """num / den to the nearest integer, a half going up, in integers (den > 0)."""
    if den <= 0:
        raise ValueError(f"roundHalfUp: the denominator {den} is not positive")
    return (2 * num + den) // (2 * den)


def columnKinds(grid: int = GRID) -> dict:
    """The original's interior columns, {x: "mem" | "dsp" | "clb"} for x = 1 .. grid - 2."""
    return {x: "mem" if (x - MEM_START) % PERIOD == 0 else "dsp" if (x - DSP_START) % PERIOD == 0 else "clb"
            for x in range(1, grid - 1)}


def bandCounts(level: int, W: int, kinds: dict) -> tuple:
    """(n_D, n_M, n_C): the DSP, memory and CLB bands of a tile W columns wide at a level in %."""
    n = {k: sum(1 for v in kinds.values() if v == k) for k in TYPE}
    nD, nM = roundHalfUp(level * n["dsp"], 100), roundHalfUp(level * n["mem"], 100)
    need = roundHalfUp(level * n["clb"], 100) - (W - 1) * (nD + nM)        # the CLB columns left for the CLB bands
    return nD, nM, max(0, roundHalfUp(need, W))


def placeBands(W: int, counts: list, kinds: dict) -> list:
    """The bands of every level: counts[i] = (n_D, n_M, n_C) of level i, no count below the level before. Returns
    per level the bands [(start column, kind)] in the order placed, so each level's list starts with the one before.
    Distances are between centres, in half columns; the interior's two edges count as points."""
    cols = sorted(kinds)
    lo2, hi2 = 2 * cols[0] - 1, 2 * cols[-1] + 1
    mid2 = (lo2 + hi2) // 2                               # the chip's centre
    used, points, bands, out = set(), [lo2, hi2], [], []
    have = dict.fromkeys(TYPE, 0)

    def fits(x0: int, kind: str) -> bool:
        return (kinds.get(x0) == kind and x0 not in used
                and all(kinds.get(x) == "clb" and x not in used for x in range(x0 + 1, x0 + W)))

    def centre2(x0: int) -> int:
        return 2 * x0 + W - 1

    for want in counts:
        for kind, n in zip(TYPE, want):
            if n < have[kind]:
                raise ValueError(f"a level takes {n} {kind} bands, fewer than the {have[kind]} of the level before")
            for _ in range(n - have[kind]):
                slots = [x for x in cols if fits(x, kind)]
                if not slots:
                    raise ValueError(f"no free slot for a {kind} band of {W} columns ({len(bands)} bands placed)")
                x0 = max(slots, key=lambda x: (min(abs(centre2(x) - p) for p in points), -abs(centre2(x) - mid2), -x))
                bands.append((x0, kind))
                points.append(centre2(x0))
                used.update(range(x0, x0 + W))
            have[kind] = n
        out.append(list(bands))
    return out


def tileSizes(xml: str) -> tuple:
    """({tile: (width, height)} in cells, the I/O pads per I/O cell) of an arch XML."""
    root = ET.fromstring(xml)
    size = {t.get("name"): (int(t.get("width", 1)), int(t.get("height", 1))) for t in root.find("tiles")}
    return size, int(root.find("tiles/tile[@name='io']/sub_tile").get("capacity", 1))


def fpgaRow(name: str, tile, level: int, bands: list, size: dict, pads: int, grid: int = GRID) -> dict:
    """One file's table row from its bands [(start column, kind)]: the counts by the column arithmetic alone."""
    rows, kinds = grid - 2, columnKinds(grid)
    cols = {k: sum(1 for v in kinds.values() if v == k) for k in TYPE}
    W, H = size["wc"] if tile else (0, 0)
    if size["clb"] != (1, 1):
        raise ValueError(f"the CLB tile is {size['clb']} cells, the column arithmetic needs 1 x 1")
    if bands and rows % H:
        raise ValueError(f"a DPE tile {H} cells tall leaves {rows % H} of a band's {rows} rows unfilled")
    nb = {k: sum(1 for _, kind in bands if kind == k) for k in TYPE}
    taken = {"dsp": nb["dsp"], "mem": nb["mem"], "clb": W * len(bands) - nb["dsp"] - nb["mem"]}      # columns
    left = {k: (cols[k] - taken[k]) * (rows // size[TYPE[k]][1]) for k in TYPE}                      # blocks
    pct = {k: f"{100 * taken[k] / cols[k]:.2f}" for k in TYPE}
    return {"file": name, "tile": f"{tile[0]}x{tile[1]}" if tile else "", "level": level, "W": W, "H": H,
            "bands": len(bands), "dsp_bands": nb["dsp"], "mem_bands": nb["mem"], "clb_bands": nb["clb"],
            "dpe_tiles": len(bands) * (rows // H) if bands else 0,
            "dpe_share_pct": f"{100 * W * len(bands) / rows:.2f}",
            "clb": left["clb"], "dsp": left["dsp"], "mem": left["mem"], "io": 4 * rows * pads,
            "clb_removed_pct": pct["clb"], "dsp_removed_pct": pct["dsp"], "mem_removed_pct": pct["mem"],
            "band_starts": ";".join(str(x) for x, _ in sorted(bands))}


def layoutBlock(note: str, bands: list, kinds: dict, grid: int = GRID) -> str:
    """The <layout> block of one file: the columns the bands did not take, then the bands."""
    taken = {x for x, kind in bands if kind != "clb"}
    lines = ["  <layout>", f"    <!-- DSE stage 2 (dse/stage2/PLAN.md), written by dse/stage2/gen_arch.py: {note} -->",
             f'    <fixed_layout name="{LAYOUT}" width="{grid}" height="{grid}">',
             f'      <perimeter type="io" priority="{PRIORITY["io"]}"/>',
             f'      <corners type="EMPTY" priority="{PRIORITY["corners"]}"/>',
             f'      <fill type="clb" priority="{PRIORITY["fill"]}"/>']
    for x in sorted(kinds):
        if kinds[x] != "clb" and x not in taken:
            for tile, prio in (("EMPTY", PRIORITY["EMPTY"]), (TYPE[kinds[x]], PRIORITY["column"])):
                lines.append(f'      <col type="{tile}" startx="{x}" starty="1" priority="{prio}"/>')
    lines += [f'      <col type="wc" startx="{x}" starty="1" priority="{PRIORITY["wc"]}"/>' for x, _ in sorted(bands)]
    return "\n".join(lines + ["    </fixed_layout>", "  </layout>"])


def splitLayout(xml: str) -> tuple:
    """(the text before the <layout> block, the block, the text after) of an arch XML, which must hold exactly one."""
    found = list(LAYOUT_RE.finditer(xml))
    if len(found) != 1 or xml.count("<layout") != 1 or xml.count("</layout>") != 1:
        raise ValueError(f"{len(found)} <layout> blocks, expected 1")
    return xml[:found[0].start()], found[0].group(0), xml[found[0].end():]


def fileName(tile, level: int) -> str:
    return f"{tile[0]}x{tile[1]}_{level:02d}.xml"


def baseText(name: str) -> str:
    """The stage-1 XML a file starts from: the tile's, or the first tile's for the original."""
    R, C = TILES[0] if name == ORIGINAL else map(int, name.split("_")[0].split("x"))
    return (BASE_DIR / f"nl_dpe_{R}x{C}_auto.xml").read_text(encoding="utf-8")


def tableText(rows: list) -> str:
    out = io.StringIO()
    w = csv.DictWriter(out, FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


def build() -> tuple:
    """({file name: XML text}, the table's CSV text) of the 26 files, the original first."""
    files, rows, kinds = {}, [], columnKinds()
    for i, tile in enumerate(TILES):
        base = baseText(fileName(tile, 0))
        before, _, after = splitLayout(base)
        size, pads = tileSizes(base)
        W = size["wc"][0]
        if i == 0:
            files[ORIGINAL] = before + layoutBlock("the original, no DPE tile", [], kinds) + after
            rows.append(fpgaRow(ORIGINAL, None, 0, [], size, pads))
        for level, bands in zip(LEVELS, placeBands(W, [bandCounts(level, W, kinds) for level in LEVELS], kinds)):
            note = f"{tile[0]}x{tile[1]} at {level} %, {len(bands)} DPE bands of {W} columns"
            files[fileName(tile, level)] = before + layoutBlock(note, bands, kinds) + after
            rows.append(fpgaRow(fileName(tile, level), tile, level, bands, size, pads))
    return files, tableText(rows)


def gridCounts(xml: str) -> dict:
    """What VPR builds from an arch XML's one fixed layout, by its layout rules (VTR's architecture reference, "FPGA
    Grid Layout"): a spec fills its region with whole blocks, bottom up; a block is placed only where it fits the
    grid and nothing of higher priority lies under it; what it covers of lower priority is replaced, and a block it
    covers only in part is removed, its other cells left empty. Returns {tile: blocks}, "io" in pads, and "EMPTY" =
    the interior's empty cells. Two specs of equal priority on one cell are an error here (VPR warns and takes the
    last). Modelled: <perimeter>, <corners>, <fill>, <col>."""
    root = ET.fromstring(xml)
    size, pads = tileSizes(xml)
    size["EMPTY"] = (1, 1)
    layouts = list(root.find("layout"))
    if len(layouts) != 1 or layouts[0].tag != "fixed_layout":
        raise ValueError("the layout is not one fixed layout")
    gw, gh = int(layouts[0].get("width")), int(layouts[0].get("height"))
    cell = {}                                            # (x, y) -> (tile, priority, its block's root x, root y)

    def put(kind: str, prio: int, x0: int, y0: int) -> None:
        w, h = size[kind]
        if x0 + w > gw or y0 + h > gh:
            return
        span = [(x, y) for x in range(x0, x0 + w) for y in range(y0, y0 + h)]
        under = {cell[c] for c in span if c in cell}
        top = max((u[1] for u in under), default=LOWEST)
        if prio < top:
            return
        if prio == top:
            raise ValueError(f"{kind} at ({x0}, {y0}) lies on a spec of the same priority {prio}")
        for c in span:
            cell[c] = (kind, prio, x0, y0)
        for k, p, rx, ry in under:
            if k != "EMPTY":
                for c in ((x, y) for x in range(rx, rx + size[k][0]) for y in range(ry, ry + size[k][1])):
                    if cell[c] == (k, p, rx, ry):
                        cell[c] = ("EMPTY", LOWEST, c[0], c[1])

    for spec in layouts[0]:
        kind, prio = spec.get("type"), int(spec.get("priority"))
        if kind not in size:
            raise ValueError(f"<{spec.tag}> names the unknown tile {kind!r}")
        w, h = size[kind]
        if spec.tag in ("perimeter", "corners") and (w, h) != (1, 1):
            raise ValueError(f"<{spec.tag}> of a {w} x {h} tile is not modelled")
        if spec.tag == "perimeter":
            starts = [(x, y) for x in range(gw) for y in range(gh) if x in (0, gw - 1) or y in (0, gh - 1)]
        elif spec.tag == "corners":
            starts = [(x, y) for x in (0, gw - 1) for y in (0, gh - 1)]
        elif spec.tag == "fill":
            starts = [(x, y) for x in range(0, gw, w) for y in range(0, gh, h)]
        elif spec.tag == "col":
            x0, step = int(spec.get("startx")), spec.get("repeatx")
            xs = range(x0, gw, int(step)) if step else [x0]
            starts = [(x, y) for x in xs for y in range(int(spec.get("starty", 0)), gh, h)]
        else:
            raise ValueError(f"<{spec.tag}> is not modelled")
        for x, y in starts:
            put(kind, prio, x, y)
    counts = dict.fromkeys(list(size), 0)
    for (x, y), (kind, _, rx, ry) in cell.items():
        if kind == "EMPTY":
            counts["EMPTY"] += 0 < x < gw - 1 and 0 < y < gh - 1
        elif (x, y) == (rx, ry):
            counts[kind] += 1
    counts["io"] *= pads
    return counts


def fileProblems(name: str, xml: str, row: dict, base: str) -> list:
    """What is wrong with one file against its table row and the stage-1 XML it starts from (empty: nothing)."""
    try:
        before, _, after = splitLayout(xml)
        lay = list(ET.fromstring(xml).find("layout"))[0]
        counts = gridCounts(xml)
        size, _ = tileSizes(xml)
    except (ValueError, ET.ParseError) as e:
        return [f"{name}: {e}"]
    probs = []
    b0, _, a0 = splitLayout(base)
    if (before, after) != (b0, a0):
        probs.append("differs from its stage-1 XML outside the <layout> block")
    if (lay.get("name"), lay.get("width"), lay.get("height")) != (LAYOUT, str(GRID), str(GRID)):
        probs.append(f"the layout is {lay.get('name')} {lay.get('width')} x {lay.get('height')}, "
                     f"not {LAYOUT} {GRID} x {GRID}")
    rows, kinds = GRID - 2, columnKinds()
    starts = [int(x) for x in row["band_starts"].split(";") if x]
    listed = {t: sorted(int(c.get("startx")) for c in lay.iter("col") if c.get("type") == t)
              for t in ("wc", "dsp_top", "memory")}
    want = {"wc": starts, **{TYPE[k]: sorted(x for x, v in kinds.items() if v == k and x not in starts)
                             for k in ("dsp", "mem")}}
    if listed != want:
        probs.append(f"its columns {listed} are not the row's {want}")
    empty = sum(len(want[t]) * (rows % size[t][1]) for t in ("dsp_top", "memory"))
    table = {"wc": int(row["dpe_tiles"]), "clb": int(row["clb"]), "dsp_top": int(row["dsp"]),
             "memory": int(row["mem"]), "io": int(row["io"]), "EMPTY": empty}
    grid = {t: counts.get(t, 0) for t in table}
    if grid != table:
        probs.append(f"its grid has {grid}, its row {table}")
    return [f"{name}: {p}" for p in probs]


def setProblems(files: dict, table: str) -> list:
    """What is wrong with a set of files and their table against the generator's output, byte for byte."""
    good, goodTable = build()
    probs = [f"{n}: missing" for n in good if n not in files]
    probs += [f"{n}: not one of the {len(good)} files" for n in files if n not in good]
    probs += [f"{n}: differs from the generator's output" for n in good if n in files and files[n] != good[n]]
    return probs + (["the table differs from the generator's output"] if table != goodTable else [])


def problems(files: dict, table: str) -> list:
    """setProblems, then every file's grid against its row of the table."""
    probs = setProblems(files, table)
    rows = {r["file"]: r for r in csv.DictReader(io.StringIO(table))}
    for name in sorted(files):
        if name in rows and (name == ORIGINAL or re.fullmatch(r"\d+x\d+_\d+\.xml", name)):
            probs += fileProblems(name, files[name], rows[name], baseText(name))
        else:
            probs.append(f"{name}: no table row")
    return probs


def staged() -> tuple:
    """The files on disk: ({name: text} of dse/stage2/arch/, the table's text, "" if there is none)."""
    files = {p.name: p.read_text(encoding="utf-8") for p in sorted(ARCH_DIR.glob("*"))} if ARCH_DIR.is_dir() else {}
    return files, TABLE.read_text(encoding="utf-8") if TABLE.is_file() else ""


def write() -> None:
    files, table = build()
    ARCH_DIR.mkdir(parents=True, exist_ok=True)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (ARCH_DIR / name).write_text(text, encoding="utf-8")
    TABLE.write_text(table, encoding="utf-8")
    print(f"gen_arch: wrote {len(files)} files to {ARCH_DIR.relative_to(ROOT)}/ and {TABLE.relative_to(ROOT)}")


def sameFpga(xmls: list) -> bool:
    """True if the arch XMLs are equal once the DPE tile, the DPE block and the layout are taken out."""
    def rest(xml: str) -> bytes:
        root = ET.fromstring(xml)
        for parent, child in (("tiles", "tile[@name='wc']"), ("complexblocklist", "pb_type[@name='wc']")):
            root.find(parent).remove(root.find(f"{parent}/{child}"))
        root.remove(root.find("layout"))
        return ET.tostring(root)
    return len({rest(x) for x in xmls}) == 1


# PLAN.md's numbers ("Fixed inputs"), typed here by hand: per band width the levels 5, 10, 15, 20, 25 %
PLAN_ORIGINAL = {"clb": 86625, "dsp": 1560, "mem": 3140, "io": 10080, "dpe_tiles": 0, "bands": 0}
PLAN_TILES = {(512, 64): [280, 560, 840, 1120, 1400], (256, 64): [504, 1008, 1512, 2016, 2520],
              (256, 128): [315, 693, 1008, 1323, 1638], (512, 128): [280, 560, 840, 1120, 1400],
              (128, 64): [840, 1680, 2520, 3360, 4200]}
PLAN_FOOTPRINT = {(512, 64): (2, 9), (256, 64): (2, 5), (256, 128): (3, 5), (512, 128): (2, 9), (128, 64): (2, 3)}
PLAN_BANDS = {2: [8, 16, 24, 32, 40], 3: [5, 11, 16, 21, 26]}
PLAN_SHARE = {2: ["5.08", "10.16", "15.24", "20.32", "25.40"], 3: ["4.76", "10.48", "15.24", "20.00", "24.76"]}
PLAN_CLB = {2: [82215, 77805, 73395, 68985, 64575], 3: [82530, 77490, 73395, 69300, 65205]}
PLAN_CLB_REMOVED = {2: ["5.09", "10.18", "15.27", "20.36", "25.45"], 3: ["4.73", "10.55", "15.27", "20.00", "24.73"]}
PLAN_DSP, PLAN_MEM = [1482, 1404, 1326, 1248, 1170], [2983, 2826, 2669, 2512, 2355]
MINI = ('<architecture><tiles><tile name="io"><sub_tile name="io" capacity="2"/></tile><tile name="clb"/>'
        '<tile name="tall" height="2"/><tile name="wide" width="2" height="3"/></tiles><layout>'
        '<fixed_layout name="t" width="7" height="7"><perimeter type="io" priority="101"/>'
        '<corners type="EMPTY" priority="102"/><fill type="clb" priority="10"/>{}</fixed_layout></layout>'
        '</architecture>')


def selfTest() -> None:
    done = [0]

    def want(what: str, got, exp) -> None:
        done[0] += 1
        if got != exp:
            raise AssertionError(f"{what}: {got!r}, expected {exp!r}")

    def fails(what: str, f) -> None:
        done[0] += 1
        try:
            f()
        except ValueError:
            return
        raise AssertionError(f"{what}: no error raised")

    # 1. the rounding: halves go up, also below zero; the plan's own halves (27.5, 17.5, 23.5, 29.5)
    for (num, den), exp in {(0, 1): 0, (1, 2): 1, (3, 2): 2, (5, 2): 3, (1, 3): 0, (2, 3): 1, (-1, 2): 0, (-3, 2): -1,
                            (10 * 275, 100): 28, (35, 2): 18, (47, 2): 24, (59, 2): 30, (5 * 275, 100): 14}.items():
        want(f"roundHalfUp({num}, {den})", roundHalfUp(num, den), exp)
    fails("roundHalfUp by 0", lambda: roundHalfUp(1, 0))

    # 2. the original's columns
    kinds = columnKinds()
    want("columns", [sum(1 for v in kinds.values() if v == k) for k in TYPE], [20, 20, 275])
    want("the first and last columns", (min(kinds), max(kinds), kinds[1], kinds[315]), (1, 315, "clb", "clb"))
    want("memory columns", [x for x, v in kinds.items() if v == "mem"], list(range(2, 307, 16)))
    want("DSP columns", [x for x, v in kinds.items() if v == "dsp"], list(range(6, 311, 16)))
    want("a 3-cell grid", columnKinds(3), {1: "clb"})

    # 3. the band counts: the plan's, then the boundaries
    for W, exp in PLAN_BANDS.items():
        want(f"bands, W = {W}", [sum(bandCounts(level, W, kinds)) for level in LEVELS], exp)
    want("W = 2 by kind", [bandCounts(level, 2, kinds) for level in LEVELS],
         [(1, 1, 6), (2, 2, 12), (3, 3, 18), (4, 4, 24), (5, 5, 30)])
    want("W = 3 by kind", [bandCounts(level, 3, kinds) for level in LEVELS],
         [(1, 1, 3), (2, 2, 7), (3, 3, 10), (4, 4, 13), (5, 5, 16)])
    want("level 0", bandCounts(0, 2, kinds), (0, 0, 0))
    want("everything, W = 1", bandCounts(100, 1, kinds), (20, 20, 275))
    want("2 % rounds the columns down to none", bandCounts(2, 2, kinds), (0, 0, 3))
    want("a band wider than the CLB share", bandCounts(5, 40, kinds), (1, 1, 0))

    # 4. the placement by hand on a strip of 10 columns (edges at 1 and 21, centre 11, in half columns)
    strip = dict.fromkeys(range(1, 11), "clb")
    want("farthest, then nearest the centre, then leftmost",
         placeBands(2, [(0, 0, 1), (0, 0, 2), (0, 0, 3)], strip),
         [[(5, "clb")], [(5, "clb"), (3, "clb")], [(5, "clb"), (3, "clb"), (7, "clb")]])
    mixed = {**strip, 4: "dsp", 8: "mem"}
    want("DSP, memory, then CLB", placeBands(2, [(1, 1, 1)], mixed), [[(4, "dsp"), (8, "mem"), (6, "clb")]])
    want("no band asked", placeBands(2, [(0, 0, 0)], mixed), [[]])
    want("one column wide", placeBands(1, [(1, 0, 0)], mixed), [[(4, "dsp")]])
    fails("a DSP band with no CLB column to its right",
          lambda: placeBands(3, [(1, 0, 0)], {**strip, 4: "dsp", 6: "mem"}))
    fails("a level below the one before", lambda: placeBands(2, [(0, 0, 2), (0, 0, 1)], strip))
    fails("more bands than the strip holds", lambda: placeBands(2, [(0, 0, 6)], strip))
    fails("a second band on the only DSP column", lambda: placeBands(2, [(2, 0, 0)], mixed))

    # 5. the real device: per width, each level starts with the one before; the bands lie in the interior, on columns
    #    of their kind, apart from each other
    for W in (2, 3):
        counts = [bandCounts(level, W, kinds) for level in LEVELS]
        levels = placeBands(W, counts, kinds)
        for i, bands in enumerate(levels):
            tag = f"W = {W} at {LEVELS[i]} %"
            want(f"{tag}: by kind", tuple(sum(1 for _, k in bands if k == kind) for kind in TYPE), counts[i])
            want(f"{tag}: keeps the level before", bands[:len(levels[i - 1])] if i else [], levels[i - 1] if i else [])
            want(f"{tag}: kinds", all(kinds[x] == k and all(kinds.get(x + d) == "clb" for d in range(1, W))
                                      for x, k in bands), True)
            starts = sorted(x for x, _ in bands)
            want(f"{tag}: no band touches another", all(b - a > W for a, b in zip(starts, starts[1:])), True)
            want(f"{tag}: inside", (starts[0] >= 1, starts[-1] + W - 1 <= 315), (True, True))

    # 6. the 26 files and the table against the plan's numbers
    files, table = build()
    rows = list(csv.DictReader(io.StringIO(table)))
    want("the table's columns", list(rows[0]), FIELDS)
    want("the files", list(files), [ORIGINAL] + [fileName(t, level) for t in TILES for level in LEVELS])
    want("the rows", [r["file"] for r in rows], list(files))
    want("the tiles are stage-1 configs", all(t in CONFIGS for t in TILES), True)
    want("the original", {k: int(rows[0][k]) for k in PLAN_ORIGINAL}, PLAN_ORIGINAL)
    want("the original's shares", [rows[0][k] for k in FIELDS if k.endswith("_pct")], ["0.00"] * 4)
    for t in TILES:
        mine = [r for r in rows if r["tile"] == f"{t[0]}x{t[1]}"]
        W, tag = PLAN_FOOTPRINT[t][0], f"{t[0]}x{t[1]}"
        want(f"{tag}: footprint", {(int(r["W"]), int(r["H"])) for r in mine}, {PLAN_FOOTPRINT[t]})
        want(f"{tag}: levels", [int(r["level"]) for r in mine], list(LEVELS))
        for key, exp in (("dpe_tiles", PLAN_TILES[t]), ("bands", PLAN_BANDS[W]), ("clb", PLAN_CLB[W]),
                         ("dsp", PLAN_DSP), ("mem", PLAN_MEM), ("io", [10080] * 5)):
            want(f"{tag}: {key}", [int(r[key]) for r in mine], exp)
        want(f"{tag}: share", [r["dpe_share_pct"] for r in mine], PLAN_SHARE[W])
        want(f"{tag}: CLBs removed", [r["clb_removed_pct"] for r in mine], PLAN_CLB_REMOVED[W])
        for key in ("dsp_removed_pct", "mem_removed_pct"):
            want(f"{tag}: {key}", [r[key] for r in mine], [f"{level:.2f}" for level in LEVELS])
    twoWide = [t for t in TILES if PLAN_FOOTPRINT[t][0] == 2]
    for level in LEVELS:
        want(f"the 2-wide tiles take the same columns at {level} %",
             len({r["band_starts"] for r in rows if int(r["level"] or 0) == level and int(r["W"]) == 2}), 1)
    want("four 2-wide tiles", len(twoWide), 4)
    size, pads = tileSizes(baseText(ORIGINAL))
    fails("a tile height that does not divide the rows",
          lambda: fpgaRow("x", (1, 1), 5, [(5, "clb")], {**size, "wc": (2, 4)}, pads))
    fails("a CLB of 2 cells", lambda: fpgaRow("x", None, 0, [], {**size, "clb": (1, 2)}, pads))

    # 7. the grid rules by hand on a 7 x 7 grid (interior 5 x 5; 20 I/O cells of 2 pads)
    def mini(specs: str) -> dict:
        got = gridCounts(MINI.format(specs))
        return {k: v for k, v in got.items() if v}
    tall = '<col type="tall" startx="2" starty="1" priority="20"/>'
    under = '<col type="EMPTY" startx="2" starty="1" priority="19"/>'
    oddRowEmpty = {"io": 40, "clb": 20, "tall": 2, "EMPTY": 1}
    want("an empty interior", mini(""), {"io": 40, "clb": 25})
    want("a column of 2-cell blocks: the odd row stays CLB", mini(tall), {"io": 40, "clb": 21, "tall": 2})
    want("over an EMPTY column: the odd row is empty", mini(under + tall), oddRowEmpty)
    want("the same, the two lines swapped", mini(tall + under), oddRowEmpty)
    want("a wide block over the column: the block it cuts is removed",
         mini(tall + '<col type="wide" startx="2" starty="1" priority="30"/>'),
         {"io": 40, "clb": 18, "wide": 1, "EMPTY": 1})
    want("a lower priority does not replace", mini(tall + '<col type="wide" startx="2" starty="1" priority="15"/>'),
         {"io": 40, "clb": 21, "tall": 2})
    want("repeatx", mini('<col type="tall" startx="1" starty="1" repeatx="2" priority="20"/>'),
         {"io": 40, "clb": 13, "tall": 6})
    want("a wide block that would leave the grid", mini('<col type="wide" startx="5" starty="1" priority="30"/>'),
         {"io": 40, "clb": 25})
    fails("two specs of one priority", lambda: mini(tall + tall.replace("tall", "wide")))
    fails("an unknown tile", lambda: mini('<col type="nope" startx="2" starty="1" priority="20"/>'))
    fails("a spec that is not modelled", lambda: mini('<region type="clb" startx="1" endx="2" priority="20"/>'))
    fails("an auto layout", lambda: gridCounts(MINI.replace("fixed_layout", "auto_layout").format("")))

    # 8. every staged text: its grid, by VPR's rules, is its row; and outside <layout> it is its stage-1 XML
    want("the 26 files against the table", problems(files, table), [])

    # 9. the five stage-1 XMLs are one FPGA apart from the DPE tile, so the original's base does not matter
    bases = [baseText(fileName(t, 0)) for t in TILES]
    want("the five bases", sameFpga(bases), True)
    clb = '<tile name="clb" height="1"'
    want("a base with another CLB", sameFpga(bases[:1] + [bases[1].replace(clb, clb.replace('"1"', '"2"'), 1)]), False)

    # 10. planted faults: each must be reported
    name = fileName((512, 64), 10)
    xml, row, base = files[name], next(r for r in rows if r["file"] == name), baseText(name)
    band = int(row["band_starts"].split(";")[3])
    line = f'      <col type="wc" startx="{band}" starty="1" priority="{PRIORITY["wc"]}"/>\n'
    want("the planted band's line", xml.count(line), 1)
    dspLeft = next(x for x, v in sorted(kinds.items()) if v == "dsp" and str(x) not in row["band_starts"].split(";"))
    emptyLine = f'      <col type="EMPTY" startx="{dspLeft}" starty="1" priority="{PRIORITY["EMPTY"]}"/>\n'
    movedBand = row["band_starts"].replace(f";{band};", f";{band + 1};")
    faults = {
        "a band dropped": (xml.replace(line, ""), row),
        "a band moved one column": (xml.replace(line, line.replace(f'"{band}"', f'"{band + 1}"')), row),
        "a band moved onto a DSP column": (xml.replace(line, line.replace(f'"{band}"', f'"{dspLeft}"')), row),
        "a band listed twice": (xml.replace(line, line + line), row),
        "a DSP column without its EMPTY column": (xml.replace(emptyLine, ""), row),
        "a 316 x 317 layout": (xml.replace(f'width="{GRID}" height', f'width="{GRID - 1}" height'), row),
        "another layout name": (xml.replace(f'name="{LAYOUT}"', 'name="other"'), row),
        "an edit outside the layout": (xml.replace(clb, clb.replace(" height", "  height"), 1), row),
        "a second layout block": (xml + "<layout></layout>", row),
        "not XML": (xml.replace("</architecture>", ""), row),
        "a row with one CLB more": (xml, {**row, "clb": str(int(row["clb"]) + 1)}),
        "a row with one DPE tile fewer": (xml, {**row, "dpe_tiles": str(int(row["dpe_tiles"]) - 1)}),
        "a row with another band": (xml, {**row, "band_starts": movedBand}),
        "a row of another level": (xml, next(r for r in rows if r["file"] == fileName((512, 64), 15))),
    }
    want("the clean file", fileProblems(name, xml, row, base), [])
    for what, (badXml, badRow) in faults.items():
        want(f"planted: {what}", bool(fileProblems(name, badXml, badRow, base)), True)
        if badXml != xml:
            want(f"planted: {what}, against the generator", setProblems({**files, name: badXml}, table),
                 [f"{name}: differs from the generator's output"])
    want("a file missing", setProblems({k: v for k, v in files.items() if k != name}, table), [f"{name}: missing"])
    want("a file too many", setProblems({**files, "stray.xml": xml}, table), ["stray.xml: not one of the 26 files"])
    want("a table edited", setProblems(files, table.replace("86625", "86626")),
         ["the table differs from the generator's output"])
    want("no file at all", len(setProblems({}, "")), 27)
    print(f"gen_arch self-test: ALL PASS ({done[0]} checks)")


def main() -> int:
    ap = argparse.ArgumentParser(description="the 26 FPGA files of DSE stage 2 and their table")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check the staged files, write nothing")
    mode.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        selfTest()
        return 0
    if not a.check:
        write()
    files, table = staged()
    probs = problems(files, table)
    for p in probs:
        print(f"  {p}")
    print(f"gen_arch --check: {len(probs)} problem(s)" if probs else
          f"gen_arch --check: {len(files)} files and the table equal the generator's output; every grid is its row")
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
