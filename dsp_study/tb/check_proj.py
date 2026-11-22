#!/usr/bin/env python3
"""check_proj.py: side study, common. Runs dsp_proj in iverilog and compares every byte of every row of Y, in row order,
with plain integer arithmetic, sat8(X W >> SHIFT). Prints one line per case: words, wrong words, the GEMM's cycles
(start taken -> the engine's done, which comes with its last word), the output stream's (first -> last y word) with its
row rate (cycles per row: the first word of row 1 after that of row 0), and the total (start -> the module's done).
Cycles are differences of the testbench's event cycles, each sampled at the posedge that ends the cycle an output is high
in (check_dimm.py's convention).
  check_proj.py                                                    the fixed cases (the regression set)
  check_proj.py --NTOK 128 --DM 128 --D 64 [--TN 8 --CH 4 --SHIFT 7 --Q 8 --seed 11 --out DIR]   one random case"""
import argparse
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
WORK = STUDY / "work" / "tb" / "proj_cases"
SOURCES = (STUDY / "dsp" / "proj.v",)                   # dsp_gemm + dsp_proj
PARAMS = ("NTOK", "DM", "D", "TN", "CH", "SHIFT", "Q")
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import framing  # noqa: E402


def sat8(v):
    return max(-128, min(127, v))


def hexint(s):
    try:
        return int(s, 16)
    except ValueError:
        return -1                    # an x/z word: never equal to a reference word


def x_words(X):
    """The rows of X, each as 8 value words of DM bits (the row's first DM/8 bytes in the first word)."""
    return [w for row in X for w in framing.values([v & 0xff for v in row])]


def w_words(W, DM, D):
    """The columns of W, each DM bytes as 8 value words of DM bits, in column order."""
    return [w for j in range(D) for w in framing.values([W[k][j] & 0xff for k in range(DM)])]


def reference(X, W, p):
    """Y row-major as words: row m, word t = lanes j: sat8(sum_k X[m][k] W[k][t TN + j] >> SHIFT) as bytes."""
    NTOK, DM, D, TN, SHIFT = p["NTOK"], p["DM"], p["D"], p["TN"], p["SHIFT"]
    return [[sat8(sum(X[m][k] * W[k][t * TN + j] for k in range(DM)) >> SHIFT) & 0xff for j in range(TN)]
            for m in range(NTOK) for t in range(D // TN)]


def case(name, p, X, W, X2=None, W2=None, gaps=0, reset_after=0, landing=None, out=None, src=None):
    """One case through iverilog. p: the module parameters (PARAMS); X: NTOK x DM, W: DM x D ints in -128..127.
    reset_after > 0: a reset that many cycles after start, then the whole run again on X2, W2, whose words must be exactly
    Y2; `landing` says where the reset must have hit ("gemm": no word out yet; "drain": the GEMM done, words out, done
    not yet), checked from the events before it. src: the Verilog files holding dsp_proj and dsp_gemm (default: the two
    sources). Returns the counts and cycles; wrong = 0 is a pass (every word, the event protocol, the landing)."""
    NTOK, DM, D, TN, CH, SHIFT, Q = (p[k] for k in PARAMS)
    NT = D // TN
    d = Path(out) if out else WORK / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "x.hex").write_text("".join(framing.hexline(w, DM) + "\n" for w in x_words(X)))
    (d / "w.hex").write_text("".join(framing.hexline(w, DM) + "\n" for w in w_words(W, DM, D)))
    if reset_after:
        (d / "x2.hex").write_text("".join(framing.hexline(w, DM) + "\n" for w in x_words(X2)))
        (d / "w2.hex").write_text("".join(framing.hexline(w, DM) + "\n" for w in w_words(W2, DM, D)))
    vvp = d / "tb.vvp"
    params = [f"-Ptb_dsp_proj.{k}={p[k]}" for k in PARAMS]
    files = [str(f) for f in (src or SOURCES)]
    plus = [f"+dir={d}", f"+gaps={gaps}", f"+reset_after={reset_after}"]
    with open(d / "iverilog.log", "w") as fh:
        subprocess.run(["iverilog", "-g2012", "-s", "tb_dsp_proj", "-o", str(vvp), *params, str(HERE / "tb_dsp_proj.v"),
                        str(HERE / "int_sop_4.v"), *files], check=True, stdout=fh, stderr=subprocess.STDOUT)
        subprocess.run(["vvp", str(vvp), *plus], check=True, stdout=fh, stderr=subprocess.STDOUT)
    # the event log: the run after the last reset release, and what happened before it
    lines = [ln.split() for ln in (d / "y.out").read_text().splitlines() if ln.strip()]
    starts = [i for i, ln in enumerate(lines) if ln[0] == "r"]
    pre, ev = lines[:starts[-1]], lines[starts[-1] + 1:]
    kind = lambda evs, k: [e for e in evs if e[0] == k]                     # noqa: E731
    got_w = [(int(e[1]), hexint(e[2])) for e in kind(ev, "w")]
    s_cyc = [int(e[1]) for e in kind(ev, "s")]
    g_cyc = [int(e[1]) for e in kind(ev, "g")]
    d_cyc = [int(e[1]) for e in kind(ev, "d")]
    # every word, in row order, against the reference of the data the logged run saw
    want = reference(X2 if reset_after else X, W2 if reset_after else W, p)
    got = [[(w >> (8 * j)) & 0xff if w >= 0 else -1 for j in range(TN)] for _, w in got_w]
    bad = sum(g != e for g, e in zip(got, want)) + abs(len(got) - len(want))
    # the protocol: one start, the engine's done once and before the first word, done once, the cycle after the last word
    events_ok = bool(got_w) and len(s_cyc) == 1 and len(g_cyc) == 1 and len(d_cyc) == 1 \
        and g_cyc[0] < got_w[0][0] and d_cyc[0] == got_w[-1][0] + 1
    bad += 0 if events_ok else 1
    # where the reset landed, from the events before it
    pre_w, pre_g, pre_d = len(kind(pre, "w")), len(kind(pre, "g")), len(kind(pre, "d"))
    landed = {None: True, "gemm": pre_g == 0 and pre_w == 0, "drain": pre_g == 1 and pre_w >= 1 and pre_d == 0}[landing]
    bad += 0 if landed else 1
    wc = [c for c, _ in got_w]
    cycles = g_cyc[0] - s_cyc[0] if s_cyc and g_cyc else -1
    out_cycles = wc[-1] - wc[0] if wc else -1
    row_cycles = wc[NT] - wc[0] if len(wc) > NT else -1
    total = d_cyc[0] - s_cyc[0] if s_cyc and d_cyc else -1
    gapless = bool(wc) and out_cycles == len(wc) - 1
    note = ""
    if reset_after:
        note = (f", reset {'mid-GEMM' if landing == 'gemm' else 'mid-stream'} {'ok' if landed else 'MISSED'}"
                f" ({pre_w} words before it)")
    print(f"{name:<18} n {NTOK:>3} dm {DM:>3} d {D:>3} TN {TN} CH {CH} Q {Q} SHIFT {SHIFT:>2}: {len(got):>4} words, "
          f"{bad} wrong, gemm {cycles} cycles, stream {out_cycles} ({row_cycles} per row), total {total}{note}", flush=True)
    return dict(name=name, **{k: p[k] for k in PARAMS}, words=len(got), wrong=bad, cycles=cycles, out_cycles=out_cycles,
                row_cycles=row_cycles, total_cycles=total, gapless=gapless, events_ok=events_ok, landed=landed,
                pre_reset_words=pre_w)


def rnd(r, c, rng):
    return [[rng.randint(-128, 127) for _ in range(c)] for _ in range(r)]


def const(r, c, v):
    return [[v] * c for _ in range(r)]


def params(NTOK, DM, D, TN, CH=4, SHIFT=None, Q=8):
    return dict(NTOK=NTOK, DM=DM, D=D, TN=TN, CH=CH, SHIFT=(DM - 1).bit_length() if SHIFT is None else SHIFT, Q=Q)


def random_case(name, p, rng, **kw):
    X, W = rnd(p["NTOK"], p["DM"], rng), rnd(p["DM"], p["D"], rng)
    if kw.get("reset_after"):
        kw.update(X2=rnd(p["NTOK"], p["DM"], rng), W2=rnd(p["DM"], p["D"], rng))
    return case(name, p, X, W, **kw)


def shape_case(NTOK, DM, D, TN, CH, SHIFT, Q, seed=11, out=None, src=None, **_):
    """One random int8 case at a shape, the parameters as mapping.py gives them (extra keys ignored)."""
    p = params(NTOK, DM, D, TN, CH, SHIFT, Q)
    rng = random.Random(seed)
    return case(f"n{NTOK}dm{DM}d{D}", p, rnd(NTOK, DM, rng), rnd(DM, D, rng), out=out, src=src)


BT = params(128, 128, 64, 8, 4, 7, 8)      # BERT-Tiny (mapping.py head()): 256 DSPs, 8 words per row, about 40 s in iverilog
BTD = params(4, 128, 64, 8, 4, 7, 8)       # BERT-Tiny's datapath on four rows: the same 256 DSPs, chains and sums, a tenth of the cycles
SM = params(4, 16, 8, 4, 2, 4, 4)          # the small shape: 4 DSPs per lane in chains of 2, 2 words per row


def fixed_cases():
    rng = random.Random(11)
    fails = 0
    fails += random_case("bert_tiny", BT, rng)["wrong"]
    fails += random_case("small", SM, rng)["wrong"]
    # TN = Q = 2 (a load word of two bytes: the engine's narrow bank fill), chains of one DSP, idle cycles in the loads
    fails += random_case("small_ch1_gaps", params(4, 16, 8, 2, 1, 4, 2), rng, gaps=1)["wrong"]
    # D = TN: one word per row (the buffer address is the row alone)
    fails += random_case("one_word_row", params(8, 32, 8, 8, 4, 5, 8), rng)["wrong"]
    # the scaling at both ends: no shift (saturation almost everywhere), a shift leaving no saturation (negative floors)
    fails += random_case("no_shift", params(4, 16, 8, 4, 2, 0, 4), rng)["wrong"]
    fails += random_case("no_saturate", params(4, 16, 8, 4, 2, 14, 4), rng)["wrong"]
    # extremes on BERT-Tiny's datapath: -128 x -128 (the largest sum, 2^21) and 127 x -128 (the most negative) saturate at
    # SHIFT 7; at SHIFT 15 the same sums come out exact (64, -64 with the floor of -63.5, 63), lane by lane; and mixed signs
    # along k and j at the small shape
    n, dm, d = BTD["NTOK"], BTD["DM"], BTD["D"]
    fails += case("ext_neg_neg", BTD, const(n, dm, -128), const(dm, d, -128))["wrong"]
    fails += case("ext_pos_neg", BTD, const(n, dm, 127), const(dm, d, -128))["wrong"]
    exact = dict(BTD, SHIFT=15)
    fails += case("ext_exact_alt", exact, const(n, dm, -128), [[-128 if j % 2 == 0 else 127 for j in range(d)] for _ in range(dm)])["wrong"]
    fails += case("ext_exact_pos", exact, const(n, dm, 127), const(dm, d, 127))["wrong"]
    n, dm, d = SM["NTOK"], SM["DM"], SM["D"]
    fails += case("ext_mixed", SM, [[127 if k % 2 == 0 else -128 for k in range(dm)] for _ in range(n)],
                  [[-128 if (k + j) % 2 else 127 for j in range(d)] for k in range(dm)])["wrong"]
    # a reset in the middle of the GEMM (the small shape; BERT-Tiny's datapath with its deeper skew), and one in the middle
    # of the output stream (the small shape; BERT-Tiny's 1,024-word drain), each followed by a whole run on new data whose
    # words must be exactly its Y (the landing is checked from the events before the reset)
    fails += random_case("reset_gemm_small", SM, rng, reset_after=8, landing="gemm")["wrong"]
    fails += random_case("reset_stream_small", SM, rng, reset_after=25, landing="drain")["wrong"]
    fails += random_case("reset_gemm_btd", BTD, rng, reset_after=40, landing="gemm")["wrong"]
    fails += random_case("reset_stream_bt", BT, rng, reset_after=1600, landing="drain")["wrong"]
    return fails


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in PARAMS:
        ap.add_argument(f"--{k}", type=int)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    given = {k: getattr(a, k) for k in PARAMS if getattr(a, k) is not None}
    if given:
        if any(k not in given for k in ("NTOK", "DM", "D")):
            ap.error("a shape needs --NTOK, --DM and --D")
        p = {**dict(CH=4, Q=8), **given}
        p.setdefault("TN", p["Q"])
        p.setdefault("SHIFT", (p["DM"] - 1).bit_length())      # the module's default, clog2(DM)
        r = shape_case(**p, seed=a.seed, out=a.out)
        print("PASS" if not r["wrong"] else f"FAIL: {r['wrong']} wrong words")
        return 1 if r["wrong"] else 0
    fails = fixed_cases()
    print("ALL PASS" if not fails else f"FAIL: {fails} wrong words")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
