#!/usr/bin/env python3
"""check_attention_o.py — runs a head with the output projection in iverilog and checks each word of Y.

The heads: hybrid_attention_o and dsp_attention_o (design_notes.md). Testbench: tb_attention_o.v.
Reference: the O rows of the head (check_attention.reference), then the output projection with the arithmetic of
the variant: Hybrid trunc8(O Wo); DSP-only sat8(O Wo >> log2 D). The Hybrid head takes token plane words and gives
Y plane words, as the DPE-based head; the DSP-only head takes and gives value words.
A case fails on a wrong word, on a word after done, on a write to a full o_rows FIFO, and on a crossbar error flag.
It prints one line: the words, the wrong words, the cycles start -> done, and the cycles of the first and last word.

  check_attention_o.py --variant hybrid|dsp --NSEQ 32 --DM 64 --D 32 [--BKV 16 --R 128 --C 64 --seed 11 --out DIR]
"""
import argparse
import os
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parent
WORK = STUDY / "work" / "tb" / "attention_o_cases"
TMP = STUDY / "work" / "tmp"
TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(TMP))
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import check_attention as ca  # noqa: E402   (the inputs of the head and its reference)
import framing  # noqa: E402

PARAMS = ca.PARAMS


def y_reference(variant, p, O, Wo):
    """The Y rows: O is NSEQ x D, Wo is D x DM (int8). The projection of the variant with K = D, N = DM."""
    return ca.project(variant, O, Wo, dict(p, DM=p["D"], D=p["DM"]))


def y_words(variant, p, Y):
    """The Y words in the order the head sends them."""
    DM, D, R, C = p["DM"], p["D"], p["R"], p["C"]
    Q = min(R, C) // 8
    if variant == "hybrid":                       # gemm_top: a row is 8 plane words of YW bits; columns after DM are 0
        HO = -(-DM // C)
        YW = HO * (C if HO > 1 else DM)
        return [w for row in Y for w in framing.planes([v & 0xff for v in row] + [0] * (YW - DM))], YW
    NI = DM // 3 if DM % 3 == 0 else DM           # dsp_attention_o: PO instances side by side, D/Q words for each row
    PO, TNO, NT = DM // NI, Q * NI // D, D // Q
    words = []
    for row in Y:
        for t in range(NT):
            w = 0
            for pi in range(PO):
                for j in range(TNO):
                    w |= (row[pi * NI + t * TNO + j] & 0xff) << (8 * (pi * TNO + j))
            words.append(w)
    return words, PO * TNO * 8


def write_wo(d, variant, p, Wo):
    DM, D, R, C = p["DM"], p["D"], p["R"], p["C"]
    if variant == "hybrid":                       # the HO tiles: tile h has rows 0 .. D-1 and columns h C .. of Wo
        HO = -(-DM // C)
        by = [Wo[r][h * C + c] & 0xff if r < D and h * C + c < DM else 0
              for h in range(HO) for r in range(R) for c in range(C)]
        (d / "wo.hex").write_text("".join(f"{b:02x}\n" for b in by))
    else:                                         # the wo port: DM columns, each D bytes as 8 words of D bits
        words = [w for j in range(DM) for w in framing.values([Wo[k][j] & 0xff for k in range(D)])]
        (d / "wo.hex").write_text("".join(framing.hexline(w, D) + "\n" for w in words))


def case(name, variant, p, X, W3, Wo, out=None, quiet=False):
    d = Path(out) if out else WORK / f"{name}_{variant}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "o.out").write_text("")
    hybrid = variant == "hybrid"
    files = [str(f) for f in (ca.HYBRID_SRC if hybrid else ca.DSP_SRC)]
    defs = ["-DSIM", "-DHEAD_HYBRID"] if hybrid else ["-DHEAD_DSP"]
    params = [f"-Ptb_attention_o.{k}={p[k]}" for k in PARAMS]
    head = f"{name:<18} {variant:<6} n {p['NSEQ']:>4} dm {p['DM']:>4} d {p['D']:>2} {p['R']}x{p['C']}"
    res = dict(name=name, variant=variant, **{k: p[k] for k in PARAMS}, dir=str(d))

    def finish(wrong, text, **more):
        res.update(wrong=wrong, line=f"{head}: {text}", **more)
        if not quiet:
            print(res["line"], flush=True)
        return res

    with open(d / "iverilog.log", "w") as fh:
        comp = subprocess.run(["iverilog", "-g2012", "-s", "tb_attention_o", *defs, "-o", str(d / "tb.vvp"), *params,
                               str(HERE / "tb_attention_o.v"), str(HERE / "int_sop_4.v"), *files],
                              stdout=fh, stderr=subprocess.STDOUT)
    if comp.returncode != 0:
        return finish(1, f"FAIL: iverilog exit {comp.returncode}, {d / 'iverilog.log'}", cycles=None)
    ca.write_inputs(d, variant, p, X, W3)
    write_wo(d, variant, p, Wo)
    ref = ca.reference(variant, p, X, *W3)
    want, YW = y_words(variant, p, y_reference(variant, p, ref["O"], Wo))
    with open(d / "iverilog.log", "a") as fh:
        subprocess.run(["vvp", "-n", str(d / "tb.vvp"), f"+dir={d}"], stdout=fh, stderr=subprocess.STDOUT)
    lines = [ln.split() for ln in (d / "o.out").read_text().splitlines() if ln.strip()]
    ev = lambda k: [ln for ln in lines if ln[0] == k]              # noqa: E731
    s, dn, w = ev("s"), ev("d"), ev("w")
    got = [ca.hexint(x[2]) for x in w]
    meta = {ln[0]: int(ln[1]) for ln in lines if ln[0] in ("ovf", "omax", "err")}
    bad = sum(a != b for a, b in zip(got, want)) + abs(len(got) - len(want))
    s0 = int(s[0][1]) if s else None
    d0 = int(dn[0][1]) if dn else None
    late = sum(1 for x in w if d0 is not None and int(x[1]) >= d0)            # a word in or after the done cycle
    protocol = len(s) == 1 and len(dn) == 1 and not ev("stall") and bool(w) and d0 == int(w[-1][1]) + 1
    monitors = abs(meta.get("ovf", -1)) + abs(meta.get("err", -1))
    wrong = bad + late + (0 if protocol else 1) + monitors
    cycles = d0 - s0 if protocol else None
    first = int(w[0][1]) - s0 if w and s else None
    last = int(w[-1][1]) - s0 if w and s else None
    return finish(wrong, f"{len(got)} words of {YW} bits, {wrong} wrong, {cycles} cycles, Y words at {first} .. {last}, "
                  f"o_rows max {meta.get('omax')}" + ("" if protocol else ", PROTOCOL")
                  + ("" if not monitors else f", ovf {meta.get('ovf')} err {meta.get('err')}"),
                  cycles=cycles, words=len(got), bad=bad, first_word=first, last_word=last, omax=meta.get("omax"))


def shape_case(variant, NSEQ, DM, D, BKV=16, R=128, C=64, OW=21, FS=7, CH=4, seed=11, out=None, **_):
    """One random int8 case at a shape."""
    p = ca.params(NSEQ, DM, D, BKV, R, C, OW, FS, CH)
    rng = random.Random(seed)
    X = ca.rnd(NSEQ, DM, rng)
    W3 = [ca.rnd(DM, D, rng) for _ in range(3)]
    Wo = ca.rnd(D, DM, rng)
    return case(f"n{NSEQ}dm{DM}d{D}", variant, p, X, W3, Wo, out=out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", choices=("hybrid", "dsp"), required=True)
    for k in PARAMS:
        ap.add_argument(f"--{k}", type=int)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    given = {k: getattr(a, k) for k in PARAMS if getattr(a, k) is not None}
    if not {"NSEQ", "DM", "D"} <= set(given):
        ap.error("a shape needs --NSEQ, --DM and --D")
    r = shape_case(a.variant, **given, seed=a.seed, out=a.out)
    print("PASS" if not r["wrong"] else f"FAIL: {r['wrong']}")
    return 1 if r["wrong"] else 0


if __name__ == "__main__":
    sys.exit(main())
