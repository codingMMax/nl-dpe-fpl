#!/usr/bin/env python3
"""check_dpe_oproj.py — runs dpe_oproj (the output projection of the DPE-based head) in iverilog and checks each Y word.

dpe_oproj = o_planes + gemm_top (dpe/attention.v). The checker takes these two modules out of dpe/attention.v and
compiles them with the simulation twin rtl/sim/gemm_top.v and the crossbar model (-DSIM). Testbench: tb_dpe_oproj.v.
Input: the O rows as the head gives them: waves of N_OC windows of I elements, 8 plane words for each wave.
Reference: Y = trunc8(O Wo), 8 plane words for each row.
A case fails on a wrong word, on a write to a full FIFO, on a crossbar error flag, and on a wrong last cycle.
It prints one line: the words, the wrong words, and the cycle of the last Y word (simulated and from the schedule).

  check_dpe_oproj.py                               the fixed cases
  check_dpe_oproj.py --DM 128 --D 64 --R 128 --C 64 --S 64 --N_OC 8 [--NRUN 2 --GAP 9 --seed 11 --out DIR]
"""
import argparse
import os
import random
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parent
WORK = STUDY / "work" / "tb" / "dpe_oproj_cases"
TMP = STUDY / "work" / "tmp"
TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(TMP))
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import check_attention as ca  # noqa: E402   (project: trunc8 of the exact product, from the oracle)
import framing  # noqa: E402

MODULE = re.compile(r"^module\s+(\w+)\b.*?^endmodule\b", re.M | re.S)
SIM = [ROOT / "rtl" / "sim" / "gemm_top.v", ROOT / "rtl" / "sim" / "dpe_nldpe.v"]
GEMM_LAT = 11                    # gemm_top at one row tile: a row's first plane in -> its first plane out


def schedule(arrive, RPW, NWV, RLW):
    """The cycles of o_planes: arrive[w] = the cycle of the first plane word of wave w (in order). Returns the cycle
    of the first plane word of each row at the GEMM's input. A word is in the FIFO's output two cycles after its
    cycle; a wave loads in 8 cycles; a row takes 10 cycles."""
    rows, free = [], 0                                     # free: the first cycle the module can take a word
    for w, t in enumerate(arrive):
        c = free
        for b in range(8):                                 # word b of the wave is there from t + b + 2
            c = max(c, t + b + 2) + 1                      # the cycle after its pop
        n = RLW if w % NWV == NWV - 1 else RPW
        rows += [c + 10 * r for r in range(n)]
        free = c + 10 * n
    return rows


def case(name, DM, D, R, C, S, N_OC, NRUN=2, GAP=9, seed=11, out=None, quiet=False):
    I = min(R, C)
    WW, HO = N_OC * I, -(-DM // C)
    YW = HO * (C if HO > 1 else DM)
    POC = S * D // I
    NWV = -(-POC // N_OC)
    RPW, RLW = WW // D, (POC - (NWV - 1) * N_OC) * I // D
    d = Path(out) if out else WORK / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "o.out").write_text("")
    head = f"{name:<16} DM {DM:>4} D {D:>2} {R}x{C} S {S:>3} N_OC {N_OC} runs {NRUN} gap {GAP:>2}"

    def finish(wrong, text, **more):
        res = dict(name=name, wrong=wrong, line=f"{head}: {text}", **more)
        if not quiet:
            print(res["line"], flush=True)
        return res

    # the two modules of the study, without the frozen head and its VTR twin of gemm_top
    mods = {m.group(1): m.group(0) for m in MODULE.finditer((STUDY / "dpe" / "attention.v").read_text())}
    (d / "dut.v").write_text(mods["o_planes"] + "\n\n" + mods["dpe_oproj"] + "\n")
    params = [f"-Ptb_dpe_oproj.{k}={v}" for k, v in dict(DM=DM, D=D, R=R, C=C, S=S, N_OC=N_OC, NRUN=NRUN, GAP=GAP).items()]
    with open(d / "iverilog.log", "w") as fh:
        comp = subprocess.run(["iverilog", "-g2012", "-s", "tb_dpe_oproj", "-DSIM", "-o", str(d / "tb.vvp"), *params,
                               str(HERE / "tb_dpe_oproj.v"), str(d / "dut.v"), *map(str, SIM)],
                              stdout=fh, stderr=subprocess.STDOUT)
    if comp.returncode != 0:
        return finish(1, f"FAIL: iverilog exit {comp.returncode}, {d / 'iverilog.log'}")
    rng = random.Random(seed)
    O = [[rng.randint(-128, 127) for _ in range(D)] for _ in range(NRUN * S)]
    Wo = [[rng.randint(-128, 127) for _ in range(DM)] for _ in range(D)]
    # the head's words: a run is its S x D tile, row-major; wave w has elements w N_OC I .. ; zeros after the tile
    words = []
    for r in range(NRUN):
        tile = [v & 0xff for row in O[r * S:(r + 1) * S] for v in row]
        tile += [0] * (NWV * WW - len(tile))
        for w in range(NWV):
            words += framing.planes(tile[w * WW:(w + 1) * WW])
    (d / "o.hex").write_text("".join(framing.hexline(x, WW) + "\n" for x in words))
    by = [Wo[r][h * C + c] & 0xff if r < D and h * C + c < DM else 0 for h in range(HO) for r in range(R) for c in range(C)]
    (d / "wo.hex").write_text("".join(f"{b:02x}\n" for b in by))
    Y = ca.project("hybrid", O, Wo, dict(R=R, C=C, DM=D, D=DM))
    want = [w for row in Y for w in framing.planes([v & 0xff for v in row] + [0] * (YW - DM))]
    with open(d / "iverilog.log", "a") as fh:
        subprocess.run(["vvp", "-n", str(d / "tb.vvp"), f"+dir={d}"], stdout=fh, stderr=subprocess.STDOUT)
    lines = [ln.split() for ln in (d / "o.out").read_text().splitlines() if ln.strip()]
    got = [(int(x[1]), ca.hexint(x[2])) for x in lines if x[0] == "w"]
    arrive = [int(x[1]) for x in lines if x[0] == "i"]
    meta = {ln[0]: int(ln[1]) for ln in lines if ln[0] in ("ovf", "omax", "err")}
    bad = sum(a != b for (_, a), b in zip(got, want)) + abs(len(got) - len(want))
    rows = schedule(arrive, RPW, NWV, RLW)
    model_last = rows[-1] + GEMM_LAT + 7 if rows else None
    sim_last = got[-1][0] if got else None
    monitors = abs(meta.get("ovf", -1)) + abs(meta.get("err", -1))
    wrong = bad + monitors + (0 if sim_last == model_last else 1)
    return finish(wrong, f"{len(got)} words of {YW} bits, {bad} wrong, last Y word at cycle {sim_last} (schedule: "
                  f"{model_last}), FIFO max {meta.get('omax')}"
                  + ("" if not monitors else f", ovf {meta.get('ovf')} err {meta.get('err')}"),
                  words=len(got), bad=bad, last=sim_last, model_last=model_last)


def fixed_cases():
    return [
        ("bert_tiny", dict(DM=128, D=64, R=128, C=64, S=64, N_OC=8)),                   # a window is one row; 2 column tiles
        ("waves_slow", dict(DM=128, D=64, R=128, C=64, S=64, N_OC=8, GAP=120)),         # the FIFO is empty between waves
        ("waves_fast", dict(DM=64, D=64, R=128, C=64, S=64, N_OC=8, GAP=0)),            # one run after the other, no gap
        ("two_rows", dict(DM=96, D=32, R=128, C=64, S=32, N_OC=3)),                     # a window is two rows; a short last wave
        ("one_run", dict(DM=64, D=32, R=128, C=64, S=32, N_OC=4, NRUN=1)),
        ("x512x128", dict(DM=192, D=64, R=512, C=128, S=128, N_OC=6, NRUN=1)),          # the other crossbar size
    ]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ("DM", "D", "R", "C", "S", "N_OC", "NRUN", "GAP"):
        ap.add_argument(f"--{k}", type=int)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    given = {k: getattr(a, k) for k in ("DM", "D", "R", "C", "S", "N_OC", "NRUN", "GAP") if getattr(a, k) is not None}
    todo = [("shape", given)] if given else fixed_cases()
    res = [case(name, **dict(dict(DM=128, D=64, R=128, C=64, S=64, N_OC=8), **kw), seed=a.seed, out=a.out)
           for name, kw in todo]
    failed = [r["name"] for r in res if r["wrong"]]
    print(f"ALL PASS ({len(res)} cases)" if not failed else f"FAIL: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
