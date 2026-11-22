#!/usr/bin/env python3
"""check_nl.py: side study, common. Runs the EXP/LOG unit of step 1 in iverilog — nl_acam (one crossbar, with the
behavior model rtl/sim/dpe_nldpe.v, identity weights and the mode preloaded) or nl_clb (CLB tables) — and compares every
output byte with the form in forms.py. Prints one line per case with the cycles: one window first word in -> last word
out, and a stream's steady period per window. Exit 1 on any mismatch.
  check_nl.py                                        the fixed cases, both forms, both units (the regression set)
  check_nl.py --unit nl_clb --E 64 --Q 8 --MODE 2 [--R 128 --C 64 --seed 11 --out DIR]    one random shape case:
                                                     one window, then a stream of 32 back to back"""
import argparse
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parent
WORK = STUDY / "work" / "tb" / "nl_cases"
SRC = {"nl_acam": [STUDY / "dpe" / "nl.v"],
       "nl_clb": [STUDY / "dsp" / "nl.v"]}
STREAM = 32                                   # windows in a stream
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import forms  # noqa: E402
import framing  # noqa: E402


def words(win, Q):
    """A window of E bytes as E/Q words of Q bytes, the first byte at the low end."""
    return [sum((win[w * Q + j] & 0xff) << (8 * j) for j in range(Q)) for w in range(len(win) // Q)]


def run(unit, E, Q, MODE, R, C, wins, gaps=False, reset_at=0, out=None, src=None):
    """One simulation of the windows (lists of E bytes) through the unit. Returns the words checked, the wrong ones, the
    crossbar's sticky error flag, the cycles first word in -> last word out and the steady period per window (the most
    common gap between consecutive windows' last words; None with fewer than two windows). After a reset only the words
    after it count: the windows from the next boundary on."""
    d = Path(out)
    d.mkdir(parents=True, exist_ok=True)
    wpw = E // Q
    (d / "in.hex").write_text("".join(framing.hexline(w, Q * 8) + "\n" for win in wins for w in words(win, Q)))
    pm = dict(E=E, Q=Q, MODE=MODE, R=R, C=C, NW=len(wins), GAPS=int(gaps), RESET_AT=reset_at)
    params = [f"-Ptb_nl.{k}={v}" for k, v in pm.items()]
    defs = [f"-DUNIT={unit}"] + (["-DSIM", "-DXBAR"] if unit == "nl_acam" else [])
    files = [str(p) for p in (src or SRC[unit])]
    if unit == "nl_acam":
        files.append(str(ROOT / "rtl/sim/dpe_nldpe.v"))
    with open(d / "iverilog.log", "w") as fh:
        subprocess.run(["iverilog", "-g2012", "-s", "tb_nl", *defs, "-o", str(d / "tb.vvp"), *params, str(HERE / "tb_nl.v"), *files],
                       check=True, stdout=fh, stderr=subprocess.STDOUT)
        subprocess.run(["vvp", str(d / "tb.vvp"), f"+dir={d}"], check=True, stdout=fh, stderr=subprocess.STDOUT)
    first_in, outs, meta = None, [], {}
    for ln in (d / "out.txt").read_text().split("\n"):
        f = ln.split()
        if not f:
            continue
        if f[0] == "reset":
            outs, first_in = [], None
        elif f[0] == "in":
            first_in = int(f[1])
        elif f[0] in ("cycles", "err"):
            meta[f[0]] = int(f[1])
        else:
            outs.append((int(f[0], 16), int(f[1])))
    first_win = (reset_at + wpw - 1) // wpw if reset_at else 0
    want = [w for win in wins[first_win:] for w in words([forms.form(MODE, forms.s8(v)) for v in win], Q)]
    got = [w for w, _ in outs]
    bad = sum(a != b for a, b in zip(got, want)) + abs(len(got) - len(want))
    err = meta.get("err", 0)
    cycles = outs[-1][1] - first_in if outs and first_in is not None else None
    ends = [t for i, (_, t) in enumerate(outs) if i % wpw == wpw - 1]
    gaps_out = [b - a for a, b in zip(ends, ends[1:])]
    period = max(set(gaps_out), key=gaps_out.count) if gaps_out else None
    return dict(words=len(got), wrong=bad + err, bad=bad, err=err, cycles=cycles, period=period,
                total=meta.get("cycles"))


def case(name, unit, E, Q, MODE, R, C, wins, gaps=False, reset_at=0, out=None, src=None):
    d = Path(out) if out else WORK / f"{name}_{unit}_{forms.NAMES[MODE].lower()}"
    r = run(unit, E, Q, MODE, R, C, wins, gaps=gaps, reset_at=reset_at, out=d, src=src)
    tail = f", period {r['period']}" if r["period"] is not None and not gaps and not reset_at else ""
    print(f"{name:<12} {unit:<7} {forms.NAMES[MODE]} E {E:>3} Q {Q} {R}x{C} {len(wins):>2} windows"
          f"{' gaps' if gaps else ''}{f' reset after {reset_at} words' if reset_at else ''}: {r['words']} words, "
          f"{r['bad']} wrong, err {r['err']}; {r['cycles']} cycles{tail}", flush=True)
    return r


def rand_win(E, rng):
    return [rng.randrange(256) for _ in range(E)]


def range_wins(E, Q):
    """256 words whose lane j carries (i + 37 j) mod 256 in word i: every lane sees every byte value once."""
    wpw = E // Q
    flat = [[(i + 37 * j) & 0xff for j in range(Q)] for i in range(256)]
    return [sum(flat[k * wpw:(k + 1) * wpw], []) for k in range(256 // wpw)]


def shape_case(E, Q, MODE, unit, R=128, C=64, seed=11, out=None, src=None, **_):
    """One window, then a stream of 32 back to back, random bytes; the parameters as mapping.py gives them (extra keys
    ignored). Returns words, wrong, cycles (one window), stream_cycles (first in -> last out) and period."""
    rng = random.Random(seed)
    base = Path(out) if out else WORK / f"shape_{unit}_{forms.NAMES[MODE].lower()}_E{E}Q{Q}"
    one = case("one", unit, E, Q, MODE, R, C, [rand_win(E, rng)], out=base / "one", src=src)
    st = case("stream", unit, E, Q, MODE, R, C, [rand_win(E, rng) for _ in range(STREAM)], out=base / "stream", src=src)
    return dict(unit=unit, E=E, Q=Q, MODE=MODE, R=R, C=C, words=one["words"] + st["words"],
                wrong=one["wrong"] + st["wrong"], crossbar_err=one["err"] + st["err"], cycles=one["cycles"],
                stream_cycles=st["cycles"], period=st["period"])


def fixed_cases():
    fails = 0
    for unit in ("nl_acam", "nl_clb"):
        for MODE in (forms.EXP, forms.LOG):
            rng = random.Random(11 + MODE)

            def c(name, E, Q, R, C, wins, **kw):
                return case(name, unit, E, Q, MODE, R, C, wins, **kw)["wrong"]

            fails += c("one", 64, 8, 128, 64, [rand_win(64, rng)])
            fails += c("stream", 64, 8, 128, 64, [rand_win(64, rng) for _ in range(STREAM)])
            fails += c("gaps", 64, 8, 128, 64, [rand_win(64, rng) for _ in range(12)], gaps=True)
            fails += c("range", 64, 8, 128, 64, range_wins(64, 8))                     # every lane, every byte value
            fails += c("extremes", 64, 8, 128, 64, [[0x80] * 64, [0x7f] * 64, [0x00] * 64, [0xff] * 64])
            fails += c("reset", 64, 8, 128, 64, [rand_win(64, rng) for _ in range(12)], gaps=True, reset_at=11)
            fails += c("small_range", 8, 1, 8, 8, range_wins(8, 1), gaps=True)         # the narrowest window, one lane
            fails += c("mid_stream", 16, 2, 32, 16, [rand_win(16, rng) for _ in range(STREAM)])   # R > E: padded rows
    return fails


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--unit", choices=("nl_acam", "nl_clb"))
    ap.add_argument("--E", type=int, default=64)
    ap.add_argument("--Q", type=int, default=8)
    ap.add_argument("--MODE", type=int, default=2, choices=(2, 3))
    ap.add_argument("--R", type=int, default=128)
    ap.add_argument("--C", type=int, default=64)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.unit:
        r = shape_case(a.E, a.Q, a.MODE, a.unit, R=a.R, C=a.C, seed=a.seed, out=a.out)
        print(f"one window {r['cycles']} cycles; {STREAM} windows {r['stream_cycles']} cycles, period {r['period']}")
        print("PASS" if not r["wrong"] else f"FAIL: {r['wrong']}")
        return 1 if r["wrong"] else 0
    fails = fixed_cases()
    print("ALL PASS" if not fails else f"FAIL: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
