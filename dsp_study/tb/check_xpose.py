#!/usr/bin/env python3
"""check_xpose.py: side study, common. Runs xpose in iverilog on random windows in both directions, with and without gaps
in the input valid and in out_go, at E = 16, 64 and 512, and once with a reset in the middle of a window; compares every
output word with the Python transpose (framing.py). Prints one line per case; exit 1 on any mismatch."""
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
WORK = STUDY / "work" / "tb" / "xpose"
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import framing  # noqa: E402


def case(name, E, p2b, nw, gaps, reset_at=0, seed=1):
    rng = random.Random(seed)
    d = WORK / name
    d.mkdir(parents=True, exist_ok=True)
    wins = [[rng.randrange(256) for _ in range(E)] for _ in range(nw)]
    fin, fout = (framing.planes, framing.values) if p2b else (framing.values, framing.planes)
    (d / "in.hex").write_text("".join(framing.hexline(w, E) + "\n" for win in wins for w in fin(win)))
    params = [f"-Ptb_xpose.{k}={v}" for k, v in dict(E=E, P2B=int(p2b), NW=nw, GAPS=int(gaps), RESET_AT=reset_at).items()]
    with open(d / "iverilog.log", "w") as fh:
        subprocess.run(["iverilog", "-g2012", "-s", "tb_xpose", "-o", str(d / "tb.vvp"), *params, str(HERE / "tb_xpose.v"),
                        str(STUDY / "dpe" / "nl.v")], check=True, stdout=fh, stderr=subprocess.STDOUT)
        subprocess.run(["vvp", str(d / "tb.vvp"), f"+dir={d}"], check=True, stdout=fh, stderr=subprocess.STDOUT)
    lines = (d / "out.txt").read_text().split()
    if reset_at:
        lines = lines[lines.index("reset") + 1:]                      # only the words after the reset count
        first = (reset_at + 7) // 8                                   # the TB resumes at the next window boundary
    else:
        first = 0
    got = [int(x, 16) for x in lines[:lines.index("cycles")]]
    want = [w for win in wins[first:] for w in fout(win)]
    bad = sum(a != b for a, b in zip(got, want)) + abs(len(got) - len(want))
    print(f"{name:<14} E {E:>3} {'planes->values' if p2b else 'values->planes'} {nw} windows gaps {int(gaps)}"
          f"{f' reset after {reset_at} words' if reset_at else ''}: {len(got)} words, {bad} wrong", flush=True)
    return bad


def main() -> int:
    fails = 0
    fails += case("p2b_plain", 64, True, 12, False)
    fails += case("p2b_gaps", 64, True, 12, True, seed=2)
    fails += case("b2p_plain", 64, False, 12, False, seed=3)
    fails += case("b2p_gaps", 64, False, 12, True, seed=4)
    fails += case("narrow", 16, False, 10, True, seed=5)
    fails += case("wide", 512, True, 6, False, seed=6)
    fails += case("reset", 64, True, 12, True, reset_at=11, seed=7)
    print("ALL PASS" if not fails else f"FAIL: {fails} wrong words")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
