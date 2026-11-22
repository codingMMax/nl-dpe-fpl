#!/usr/bin/env python3
"""check_softmax.py: side study, common. Runs dsp_softmax (the softmax kernel on DSPs, EXP and LOG in CLB tables) in
iverilog and compares every P and O with plain integer arithmetic of the same steps (the tables hold the ACAM forms, so
the reference is that of the ACAM). Prints one line per case and the cycles from start to done.
  check_softmax.py                              the fixed small and edge cases (the regression set)
  check_softmax.py --S 32 --N 32 --D 32 [--C 64 --BKV 16 --OW 21 --FS 7 --seed 13 --out DIR]
                                                one random case at a shape (LN = SO = log2 N)"""
import argparse
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parent
WORK = STUDY / "work" / "tb" / "softmax_cases"
TEMPLATE = STUDY / "dsp" / "softmax.v"              # the kernel file (hybrid/softmax.v is the same file)
sys.dont_write_bytecode = True


def s8(v):
    v &= 0xff
    return v - 256 if v > 127 else v


def exp_acam(y):
    """The ACAM's EXP form on an int8, as an unsigned byte."""
    return (1 + y + ((y * y) >> 1)) & 0xff


def log_acam(y):
    return s8(y - 1)


def sat8(v):
    return max(-128, min(127, v))


def model(s, op, S, BKV, N, D, LN, SO, FS, Q, TO):
    """s[block][row][key], op[block][row][col] -> (P words, O rows)."""
    B = N // BKV
    m = [-128] * S
    lq = [0] * S
    oq = [[0] * D for _ in range(S)]
    P = []
    for b in range(B):
        for r in range(S):
            rm = max(s[b][r])
            mn = rm if b == 0 else max(m[r], rm)
            x = [max(v - mn, -128) for v in s[b][r]]
            p = [exp_acam(v) for v in x]
            P.append(p)
            a = exp_acam(max(m[r] - mn, -128))
            m[r] = mn
            if b == 0:
                lnew, onew = sum(p), [op[b][r][c] for c in range(D)]
            else:
                lnew = ((a * lq[r]) << LN) + sum(p)
                onew = [((a * oq[r][c]) << SO) + op[b][r][c] for c in range(D)]
            lq[r] = min(lnew >> LN, 127)
            oq[r] = [sat8(v >> SO) for v in onew]
    inv = [exp_acam(s8(~log_acam(v))) for v in lq]
    Y = [[sat8((inv[r] * oq[r][c]) >> FS) for c in range(D)] for r in range(S)]
    return P, Y


def case(name, S, BKV, N, D, C, LN, SO, FS, gen_s, gen_o, OW=21, out=None, src=None):
    """One case through iverilog; returns the counts (words, wrong words, cycles). src: the Verilog files holding
    dsp_softmax (default: dsp/softmax.v)."""
    Q, B = C // 8, N // BKV
    TO, WPR = D * Q // BKV, BKV // Q
    d = Path(out) if out else WORK / name
    d.mkdir(parents=True, exist_ok=True)
    s = [[[gen_s() for _ in range(BKV)] for _ in range(S)] for _ in range(B)]
    op = [[[gen_o() for _ in range(D)] for _ in range(S)] for _ in range(B)]
    with open(d / "s.hex", "w") as fh:
        for b in range(B):
            for r in range(S):
                for w in range(WPR):
                    fh.write("".join(f"{s[b][r][w * Q + q] & 0xff:02x}" for q in reversed(range(Q))) + "\n")
    with open(d / "op.hex", "w") as fh:
        for b in range(B):
            for r in range(S):
                for w in range(WPR):
                    v = 0
                    for g in range(TO):
                        v |= (op[b][r][w * TO + g] & ((1 << OW) - 1)) << (g * OW)
                    fh.write(f"{v:x}\n")
    vvp = d / "tb.vvp"
    pm = dict(S=S, BKV=BKV, N=N, D=D, C=C, OW=OW, LN=LN, SO=SO, FS=FS)
    params = [f"-Ptb_dsp_softmax.{k}={v}" for k, v in pm.items()]
    files = [str(p) for p in (src or [TEMPLATE])]
    with open(d / "iverilog.log", "w") as fh:
        subprocess.run(["iverilog", "-g2012", "-s", "tb_dsp_softmax", "-DSIM", "-o", str(vvp), *params, str(HERE / "tb_dsp_softmax.v"),
                        str(HERE / "int_sop_4.v"), *files], check=True, stdout=fh, stderr=subprocess.STDOUT)
        subprocess.run(["vvp", str(vvp), f"+dir={d}"], check=True, stdout=fh, stderr=subprocess.STDOUT)
    P, Y = model(s, op, S, BKV, N, D, LN, SO, FS, Q, TO)
    want_p = [f"{sum(P[i][w * Q + q] << (8 * q) for q in range(Q)):0{2 * Q}x}" for i in range(len(P)) for w in range(WPR)]
    got_p = (d / "p.out").read_text().split()
    lines = (d / "y.out").read_text().split("\n")
    meta = {ln.split()[0]: int(ln.split()[1]) for ln in lines if ln.startswith("cycles")}
    got_y = [ln for ln in lines if ln and not ln.startswith("cycles")]
    want_y = [f"{sum((Y[r][w * TO + g] & 0xff) << (8 * g) for g in range(TO)):0{2 * TO}x}" for r in range(S) for w in range(WPR)]
    bad_p = sum(a != b for a, b in zip(got_p, want_p)) + abs(len(got_p) - len(want_p))
    bad_y = sum(a != b for a, b in zip(got_y, want_y)) + abs(len(got_y) - len(want_y))
    print(f"{name:<12} S {S:>3} BKV {BKV:>3} N {N:>4} D {D:>3} C {C}: P {len(got_p)} words, {bad_p} wrong; "
          f"O {len(got_y)} words, {bad_y} wrong; {meta.get('cycles')} cycles", flush=True)
    return dict(name=name, S=S, BKV=BKV, N=N, D=D, C=C, OW=OW, LN=LN, SO=SO, FS=FS, words_p=len(got_p),
                wrong_p=bad_p, words_o=len(got_y), wrong_o=bad_y, cycles=meta.get("cycles"), wrong=bad_p + bad_y)


def shape_case(S, BKV, N, D, C, OW, LN, SO, FS, seed=13, out=None, src=None, **_):
    """One random case (int8 scores, o_part in +-2^15) at a shape; the parameters as mapping.py gives them (other keys
    are not used)."""
    rng = random.Random(seed)
    r8 = lambda: rng.randint(-128, 127)  # noqa: E731
    ro = lambda: rng.randint(-(1 << 15), 1 << 15)  # noqa: E731
    return case(f"S{S}N{N}D{D}", S, BKV, N, D, C, LN, SO, FS, r8, ro, OW=OW, out=out, src=src)


def fixed_cases():
    rng = random.Random(13)
    r8 = lambda: rng.randint(-128, 127)  # noqa: E731
    small = lambda: rng.randint(-8, 8)  # noqa: E731
    ro = lambda: rng.randint(-(1 << 15), 1 << 15)  # noqa: E731
    fails = 0
    fails += case("small", 16, 8, 32, 16, 16, 5, 5, 7, r8, ro)["wrong"]
    fails += case("near_max", 16, 8, 32, 16, 16, 5, 5, 7, small, ro)["wrong"]
    fails += case("all_equal", 16, 8, 32, 16, 16, 5, 5, 7, lambda: 5, lambda: 1000)["wrong"]
    fails += case("extremes", 16, 8, 32, 16, 16, 5, 5, 7, lambda: rng.choice((-128, 127)),
                  lambda: rng.choice((-(1 << 20), (1 << 20) - 1)))["wrong"]
    fails += case("full", 64, 16, 128, 64, 64, 7, 7, 7, r8, ro)["wrong"]
    fails += case("short_S", 32, 16, 32, 32, 64, 5, 5, 7, r8, ro)["wrong"]   # S < I: rows at bytes 0..S-1
    # C = 128 (the core of the Hybrid head at 512x128): Q = 16 = BKV, so a row is one word (WPR = 1, no word index)
    fails += case("wpr1", 16, 16, 32, 16, 128, 5, 5, 7, r8, ro)["wrong"]
    fails += case("wpr1_bt", 128, 16, 128, 64, 128, 7, 7, 7, r8, ro)["wrong"]     # BERT-Tiny's softmax at 512x128
    return fails


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--S", type=int)
    ap.add_argument("--N", type=int)
    ap.add_argument("--D", type=int)
    ap.add_argument("--C", type=int, default=64)
    ap.add_argument("--BKV", type=int, default=16)
    ap.add_argument("--OW", type=int, default=21)
    ap.add_argument("--FS", type=int, default=7)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.S is not None:
        if None in (a.N, a.D):
            ap.error("--S needs --N and --D")
        LN = a.N.bit_length() - 1
        if (1 << LN) != a.N:
            ap.error("N must be a power of two")
        r = shape_case(a.S, a.BKV, a.N, a.D, a.C, a.OW, LN, LN, a.FS, seed=a.seed, out=a.out)
        print("PASS" if not r["wrong"] else f"FAIL: {r['wrong']}")
        return 1 if r["wrong"] else 0
    fails = fixed_cases()
    print("ALL PASS" if not fails else f"FAIL: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
