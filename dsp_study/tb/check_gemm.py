#!/usr/bin/env python3
"""check_gemm.py: side study, common. Runs dsp_gemm in iverilog and compares every word of C with plain integer
arithmetic, sat8(A B >> SHIFT). Prints one line per case with the cycles from start to done.
  check_gemm.py                                              the fixed small and edge cases (the regression set)
  check_gemm.py --M 64 --K 16 --N 64 [--TN 8 --CH 4 --SHIFT 5 --seed 11 --out DIR]   one random case at a shape"""
import argparse
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
WORK = STUDY / "work" / "tb" / "gemm_cases"
TEMPLATE = STUDY / "dsp" / "proj.v"                   # dsp_gemm, the projection's engine
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import framing  # noqa: E402


def sat8(v):
    return max(-128, min(127, v))


def case(name, M, K, N, TN, CH, SHIFT, A, B, out=None, src=None):
    """One case through iverilog; returns the counts (words, wrong words, cycles). src: the Verilog files holding
    dsp_gemm (default: the template)."""
    d = Path(out) if out else WORK / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "a.hex").write_text("".join(framing.hexline(w, K) + "\n" for m in range(M)
                                     for w in framing.values([x & 0xff for x in A[m]])))
    (d / "b.hex").write_text("".join(framing.hexline(w, K) + "\n" for n in range(N)
                                     for w in framing.values([B[k][n] & 0xff for k in range(K)])))
    vvp = d / "tb.vvp"
    params = [f"-Ptb_dsp_gemm.{k}={v}" for k, v in dict(M=M, K=K, N=N, TN=TN, CH=CH, SHIFT=SHIFT).items()]
    files = [str(p) for p in (src or [TEMPLATE])]
    with open(d / "iverilog.log", "w") as fh:
        subprocess.run(["iverilog", "-g2012", "-s", "tb_dsp_gemm", "-o", str(vvp), *params, str(HERE / "tb_dsp_gemm.v"), str(HERE / "int_sop_4.v"),
                        *files], check=True, stdout=fh, stderr=subprocess.STDOUT)
        subprocess.run(["vvp", str(vvp), f"+dir={d}"], check=True, stdout=fh, stderr=subprocess.STDOUT)
    lines = (d / "c.out").read_text().split()
    cycles = int(lines[lines.index("cycles") + 1])
    words = [w for i, w in enumerate(lines) if i < lines.index("cycles")]
    want = []
    for t in range(N // TN):
        for m in range(M):
            want.append([sat8(sum(A[m][k] * B[k][t * TN + j] for k in range(K)) >> SHIFT) for j in range(TN)])
    got = []
    for w in words:
        b = bytes.fromhex(w)[::-1]
        got.append([x - 256 if x > 127 else x for x in b])
    bad = sum(g != e for g, e in zip(got, want)) + abs(len(got) - len(want))
    print(f"{name:<14} M {M:>3} K {K:>3} N {N:>3} TN {TN} CH {CH}: {len(got)} words, {bad} wrong, {cycles} cycles", flush=True)
    return dict(name=name, M=M, K=K, N=N, TN=TN, CH=CH, SHIFT=SHIFT, words=len(got), wrong=bad, cycles=cycles)


def rnd(r, c, rng):
    return [[rng.randint(-128, 127) for _ in range(c)] for _ in range(r)]


def const(r, c, v):
    return [[v] * c for _ in range(r)]


def shape_case(M, K, N, TN=8, CH=4, SHIFT=5, seed=11, out=None, src=None, **_):
    """One random int8 case at a shape; the parameters as mapping.py gives them (extra keys ignored)."""
    rng = random.Random(seed)
    return case(f"M{M}K{K}N{N}", M, K, N, TN, CH, SHIFT, rnd(M, K, rng), rnd(K, N, rng), out=out, src=src)


def fixed_cases():
    rng = random.Random(11)
    fails = 0
    fails += case("small", 8, 16, 8, 4, 2, 5, rnd(8, 16, rng), rnd(16, 8, rng))["wrong"]
    fails += case("one_tile", 4, 8, 2, 2, 1, 0, rnd(4, 8, rng), rnd(8, 2, rng))["wrong"]
    fails += case("zero", 8, 16, 8, 4, 4, 5, const(8, 16, 0), rnd(16, 8, rng))["wrong"]
    fails += case("max_pos", 8, 16, 8, 4, 4, 5, const(8, 16, -128), const(16, 8, -128))["wrong"]
    fails += case("max_neg", 8, 16, 8, 4, 4, 5, const(8, 16, 127), const(16, 8, -128))["wrong"]
    fails += case("no_saturate", 8, 16, 8, 8, 4, 12, rnd(8, 16, rng), rnd(16, 8, rng))["wrong"]
    fails += case("k32", 16, 32, 8, 4, 4, 5, rnd(16, 32, rng), rnd(32, 8, rng))["wrong"]      # one bank per load word
    fails += case("full", 64, 64, 16, 8, 4, 5, rnd(64, 64, rng), rnd(64, 16, rng))["wrong"]
    fails += case("pv_lanes", 64, 16, 64, 32, 4, 0, rnd(64, 16, rng), rnd(16, 64, rng))["wrong"]  # the PV tile spec
    return fails


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--M", type=int)
    ap.add_argument("--K", type=int)
    ap.add_argument("--N", type=int)
    ap.add_argument("--TN", type=int, default=8)
    ap.add_argument("--CH", type=int, default=4)
    ap.add_argument("--SHIFT", type=int, default=5)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.M is not None:
        if None in (a.K, a.N):
            ap.error("--M needs --K and --N")
        r = shape_case(a.M, a.K, a.N, a.TN, a.CH, a.SHIFT, seed=a.seed, out=a.out)
        print("PASS" if not r["wrong"] else f"FAIL: {r['wrong']} wrong words")
        return 1 if r["wrong"] else 0
    fails = fixed_cases()
    print("ALL PASS" if not fails else f"FAIL: {fails} wrong words")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
