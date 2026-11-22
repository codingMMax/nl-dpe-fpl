#!/usr/bin/env python3
"""overuse.py <VPR run folder>: where the overused wires of a failed route are. Read-only.
It reads <circuit>.place and <circuit>.route. A wire (CHANX, CHANY) or a pin (IPIN, OPIN) has capacity 1: it is
overused when two or more nets use it. A crossbar is a block with the name 'dpe~...'; its tile is W wide and H tall.
The table has one row for each crossbar: position, input pins in use, different input nets, overused wires that touch
the tile or the channel next to it.
  overuse.py <folder> [--w 2] [--h 9]
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

NODE = re.compile(r"Node:\s+(\d+)\s+(\w+)\s+\((\d+),(\d+),\d+\)(?:\s+to\s+\((\d+),(\d+),\d+\))?(.*)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder")
    ap.add_argument("--w", type=int, default=2)
    ap.add_argument("--h", type=int, default=9)
    ap.add_argument("--big", type=int, default=500, help="detail rows for crossbars with this number of input nets or more")
    ap.add_argument("--all", action="store_true", help="print each crossbar; the default prints the large ones only")
    a = ap.parse_args(argv)
    d = Path(a.folder)
    place, route = next(d.glob("*.place")), next(d.glob("*.route"))

    xbar = {}                                           # name -> (x, y) of the lower left cell
    for line in place.read_text().splitlines():
        f = line.split()
        if len(f) >= 5 and f[0].startswith("dpe~"):
            xbar[f[0]] = (int(f[1]), int(f[2]))
    cell = {}                                           # (x, y) -> crossbar name, each cell of each tile
    for name, (x, y) in xbar.items():
        for i in range(a.w):
            for j in range(a.h):
                cell[(x + i, y + j)] = name

    nets = defaultdict(set)                             # node id -> nets
    info = {}                                           # node id -> (type, x0, y0, x1, y1)
    pins = defaultdict(set)                             # crossbar -> input pin names in use
    innets = defaultdict(set)                           # crossbar -> input nets
    feed = defaultdict(Counter)                         # crossbar -> the wire type and column that drives each input pin
    used = defaultdict(set)                             # (x, y) -> CHANY nodes in use that cross row y of column x
    prev = None
    net = None
    with open(route) as fh:
        for line in fh:
            if line.startswith("Net "):
                net = line.split()[1]
                continue
            m = NODE.match(line)
            if not m:
                continue
            nid, typ, x0, y0 = int(m[1]), m[2], int(m[3]), int(m[4])
            x1, y1 = (int(m[5]), int(m[6])) if m[5] else (x0, y0)
            if typ in ("CHANX", "CHANY", "IPIN", "OPIN"):
                nets[nid].add(net)
                info[nid] = (typ, x0, y0, x1, y1)
            if typ == "CHANY":
                for y in range(y0, y1 + 1):
                    used[(x0, y)].add(nid)
            if typ == "IPIN" and " wc." in m[7] and (x0, y0) in cell:
                pin = re.search(r"wc\.(\S+)", m[7])[1]
                name = cell[(x0, y0)]
                if pin not in pins[name] and prev:
                    feed[name][(prev[0], prev[1] - xbar[name][0]) if prev[0] == "CHANY" else (prev[0], 0)] += 1
                pins[name].add(pin)
                innets[name].add(net)
            prev = (typ, x0)

    over = {n: len(s) for n, s in nets.items() if len(s) > 1}
    kinds = Counter(info[n][0] for n in over)
    near = defaultdict(list)                            # crossbar -> overused nodes at the tile or one cell from it
    away = []
    for n in over:
        typ, x0, y0, x1, y1 = info[n]
        hit = None
        for name, (x, y) in xbar.items():
            if x1 >= x - 1 and x0 <= x + a.w and y1 >= y - 1 and y0 <= y + a.h:
                hit = name
                break
        (near[hit] if hit else away).append(n)

    print(f"{route}")
    print(f"overused wires and pins: {len(over)}  by type: {dict(kinds)}")
    print(f"overused wires by column x: {dict(sorted(Counter(info[n][1] for n in over).items()))}")
    print(f"at a crossbar tile or in the channel next to it: {sum(len(v) for v in near.values())}; at no crossbar: {len(away)}")
    print(f"{'crossbar':<28}{'x':>5}{'y':>5}{'input pins':>12}{'input nets':>12}{'overused':>10}")
    big = [n for n in xbar if len(innets[n]) >= a.big]
    for name, (x, y) in sorted(xbar.items(), key=lambda kv: -len(near[kv[0]])):
        if a.all or name in big:
            print(f"{name:<28}{x:>5}{y:>5}{len(pins[name]):>12}{len(innets[name]):>12}{len(near[name]):>10}")
    small = Counter(len(innets[n]) for n in xbar if n not in big)
    print(f"the other crossbars (input nets: number of crossbars): {dict(sorted(small.items()))}; "
          f"overused at them: {sum(len(near[n]) for n in xbar if n not in big)}")
    print(f"detail of the crossbars with {a.big} input nets or more")
    print("  input pins by the wire that drives the pin: CHANY -1 = channel left of the tile, CHANY 0 = channel between the")
    print("  two columns of the tile, CHANY +1 = channel right of the tile, CHANX = a horizontal channel")
    print("  used wires: vertical wires in use in that channel, the highest count over the rows of the tile")
    for name in sorted(big, key=lambda n: xbar[n]):
        x, y = xbar[name]
        f = feed[name]
        byc = {dx: f.get(("CHANY", dx), 0) for dx in (-1, 0, 1)}
        fill = {dx: max(len(used[(x + dx, yy)]) for yy in range(y, y + a.h)) for dx in (-1, 0, 1)}
        share = {o: len(innets[name] & innets[o]) for o in big if o != name and innets[name] & innets[o]}
        print(f"  {name} at ({x},{y}): pins from CHANY -1/0/+1 = {byc[-1]}/{byc[0]}/{byc[1]}, from CHANX = {f.get(('CHANX', 0), 0)}; "
              f"used wires -1/0/+1 = {fill[-1]}/{fill[0]}/{fill[1]}; nets shared with: {share}")
    if away:
        print(f"overused wires at no crossbar, by (x, y of the low end): {dict(Counter((info[n][1], info[n][2]) for n in away))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
