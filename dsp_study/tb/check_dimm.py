#!/usr/bin/env python3
"""check_dimm.py: side study, common. Runs dsp_dimm in iverilog and compares every word of every job's C, in row-major
order, with plain integer arithmetic: sat8(A B >> SHIFT) when OW = 0, the exact sum masked to OW bits otherwise; an A
value counts as an int8, or as an unsigned byte when A_UNS = 1 (the PV instance: a P byte). Prints
one line per case: words, wrong words, the cycles of one job (j_v and j_rdy high -> its last word, job 0) and the period
of back-to-back jobs (last word to last word, the final pair; all pairs in the result's `periods`). A case run with
`period=` also fails unless every pair of jobs is that many cycles apart: M NT + RW / CPW - 1 with the jobs queued
back to back, RW = the words of a B row and CPW the module's copy width (2 = the half-row copy).
  check_dimm.py                                   the fixed cases (the regression set)
  check_dimm.py --M 64 --K 64 --N 16 --TN 8 --A_SLOTS 2 --B_SLOTS 8 --TRANS_B 1 [--CH 4 --Q 8 --SHIFT 5 --OW 0
                 --A_UNS 0 --CPW 1 --seed 11 --out DIR]    one random case at a shape
  check_dimm.py --src FILE                        the fixed cases on another file holding dsp_dimm"""
import argparse
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
WORK = STUDY / "work" / "tb" / "dimm_cases"
TEMPLATE = STUDY / "dsp" / "dimm.v"
PARAMS = ("M", "K", "N", "TN", "CH", "Q", "A_SLOTS", "B_SLOTS", "TRANS_B", "SHIFT", "OW", "A_UNS", "CPW")
sys.dont_write_bytecode = True


def sat8(v):
    return max(-128, min(127, v))


def words(vals, Q):
    """Row-major values (ints, any sign) as words of Q bytes, the first value at the low end."""
    out = []
    for w in range(0, len(vals), Q):
        out.append(sum((vals[w + i] & 0xff) << (8 * i) for i in range(Q)))
    return out


def hexline(v, bits):
    return f"{v & ((1 << bits) - 1):0{(bits + 3) // 4}x}"


def b_rows(B, K, N, TRANS_B):
    """The stream rows of one B block: columns of B (K bytes) when TRANS_B, else rows of B (N bytes)."""
    if TRANS_B:
        return [[B[k][n] for k in range(K)] for n in range(N)]
    return [list(B[k]) for k in range(K)]


def case(name, p, A, B, jobs, early=0, gaps=0, reset_after=0, out=None, src=None, period=None):
    """One case through iverilog. p: the module parameters (PARAMS). A: the A matrices in stream order (A_SLOTS >= 1:
    matrix i fills slot i mod A_SLOTS, at most A_SLOTS of them; A_SLOTS = 0: one M x K matrix per job). B: the blocks
    in stream order (at most B_SLOTS). jobs: (a, b) pairs. period: the cycles every pair of consecutive jobs must be
    apart (None: not checked). Returns the counts and cycles."""
    M, K, N, TN, Q = p["M"], p["K"], p["N"], p["TN"], p["Q"]
    OW, SHIFT, TRANS_B, A_SLOTS, B_SLOTS = p["OW"], p["SHIFT"], p["TRANS_B"], p["A_SLOTS"], p["B_SLOTS"]
    amask = 0xff if p["A_UNS"] else -1                  # A_UNS: an A value is its byte, 0 .. 255
    CW = OW if OW else 8
    NT = N // TN
    d = Path(out) if out else WORK / name
    d.mkdir(parents=True, exist_ok=True)
    a_words = [w for mat in A for row in mat for w in words(row, Q)]
    b_words = [w for blk in B for row in b_rows(blk, K, N, TRANS_B) for w in words(row, Q)]
    (d / "a.hex").write_text("".join(hexline(w, Q * 8) + "\n" for w in a_words))
    (d / "b.hex").write_text("".join(hexline(w, Q * 8) + "\n" for w in b_words))
    (d / "ja.hex").write_text("".join(f"{a:x}\n" for a, _ in jobs))
    (d / "jb.hex").write_text("".join(f"{b:x}\n" for _, b in jobs))
    vvp = d / "tb.vvp"
    params = [f"-Ptb_dsp_dimm.{k}={p[k]}" for k in PARAMS]
    params += [f"-Ptb_dsp_dimm.AMAX={max(1, len(a_words))}", f"-Ptb_dsp_dimm.BMAX={max(1, len(b_words))}",
               f"-Ptb_dsp_dimm.JMAX={max(1, len(jobs))}"]
    files = [str(f) for f in (src or [TEMPLATE])]
    plus = [f"+dir={d}", f"+na={len(a_words)}", f"+nb={len(b_words)}", f"+nj={len(jobs)}", f"+early={early}",
            f"+gaps={gaps}", f"+reset_after={reset_after}"]
    with open(d / "iverilog.log", "w") as fh:
        subprocess.run(["iverilog", "-g2012", "-s", "tb_dsp_dimm", "-o", str(vvp), *params, str(HERE / "tb_dsp_dimm.v"),
                        str(HERE / "int_sop_4.v"), *files], check=True, stdout=fh,
                       stderr=subprocess.STDOUT)
        subprocess.run(["vvp", str(vvp), *plus], check=True, stdout=fh, stderr=subprocess.STDOUT)
    # the event log after the last reset release
    lines = [ln.split() for ln in (d / "c.out").read_text().splitlines() if ln.strip()]
    starts = [i for i, ln in enumerate(lines) if ln[0] == "r"]
    pre = sum(ln[0] == "w" for ln in lines[:starts[-1]])
    ev = lines[starts[-1] + 1:]
    got_w = [(int(ln[1]), hexint(ln[2])) for ln in ev if ln[0] == "w"]   # an x/z word reads as -1: never equal
    taken = [(int(ln[1]), int(ln[2]), int(ln[3])) for ln in ev if ln[0] == "j"]
    dones = [int(ln[1]) for ln in ev if ln[0] == "d"]
    # the reference, word by word in row-major order per job
    want = []
    for i, (a, b) in enumerate(jobs):
        Am = A[i] if A_SLOTS == 0 else A[a]
        Bm = B[b]
        for m in range(M):
            for t in range(NT):
                vals = []
                for j in range(TN):
                    s = sum((Am[m][k] & amask) * Bm[k][t * TN + j] for k in range(K))
                    vals.append(sat8(s >> SHIFT) & 0xff if OW == 0 else s & ((1 << OW) - 1))
                want.append(vals)
    got = [[(w >> (j * CW)) & ((1 << CW) - 1) if w >= 0 else -1 for j in range(TN)] for _, w in got_w]
    bad = sum(g != e for g, e in zip(got, want)) + abs(len(got) - len(want))
    bad += abs(len(dones) - len(jobs)) + abs(len(taken) - len(jobs))
    wpj = M * NT
    last = [got_w[(i + 1) * wpj - 1][0] for i in range(len(jobs)) if (i + 1) * wpj <= len(got_w)]
    cycles = last[0] - taken[0][0] if last and taken else -1
    periods = [b - a for a, b in zip(last, last[1:])]
    if period is not None and (not periods or any(x != period for x in periods)):
        bad += 1                         # the jobs are not the stated period apart
    period = periods[-1] if periods else -1
    print(f"{name:<13} M {M:>3} K {K:>3} N {N:>3} TN {TN:>2} CH {CH_(p)} Q {Q} A {A_SLOTS} B {B_SLOTS} T {TRANS_B} "
          f"OW {OW:>2} U {p['A_UNS']} CPW {p['CPW']}: {len(jobs):>2} jobs, {len(got)} words, {bad} wrong, {cycles} cycles, "
          f"period {period}",
          flush=True)
    return dict(name=name, **{k: p[k] for k in PARAMS}, jobs=len(jobs), words=len(got), wrong=bad, cycles=cycles,
                period=period, periods=periods, pre_reset_words=pre)


def hexint(s):
    try:
        return int(s, 16)
    except ValueError:
        return -1


def CH_(p):
    return p["CH"]


def rnd(r, c, rng):
    return [[rng.randint(-128, 127) for _ in range(c)] for _ in range(r)]


def const(r, c, v):
    return [[v] * c for _ in range(r)]


def params(M, K, N, TN, CH=4, Q=8, A_SLOTS=2, B_SLOTS=8, TRANS_B=1, SHIFT=5, OW=0, A_UNS=0, CPW=1):
    return dict(M=M, K=K, N=N, TN=TN, CH=CH, Q=Q, A_SLOTS=A_SLOTS, B_SLOTS=B_SLOTS, TRANS_B=TRANS_B, SHIFT=SHIFT, OW=OW,
                A_UNS=A_UNS, CPW=CPW)


def job_period(p):
    """Jobs queued back to back: the rows plus the block copy, which overlaps the job before it by a cycle."""
    RW = (p["K"] if p["TRANS_B"] else p["N"]) // p["Q"]
    return p["M"] * (p["N"] // p["TN"]) + RW // p["CPW"] - 1


def all_jobs(p):
    """Every A slot with every B slot (A_SLOTS >= 1, slot-major), or one job per B slot (A_SLOTS = 0)."""
    if p["A_SLOTS"] == 0:
        return [(0, b) for b in range(p["B_SLOTS"])]
    return [(a, b) for a in range(p["A_SLOTS"]) for b in range(p["B_SLOTS"])]


def random_case(name, p, jobs, rng, **kw):
    na = len(jobs) if p["A_SLOTS"] == 0 else p["A_SLOTS"]
    A = [rnd(p["M"], p["K"], rng) for _ in range(na)]
    B = [rnd(p["K"], p["N"], rng) for _ in range(p["B_SLOTS"])]
    return case(name, p, A, B, jobs, **kw)


def shape_case(M, K, N, TN, CH, Q, A_SLOTS, B_SLOTS, TRANS_B, SHIFT, OW, A_UNS=0, CPW=1, seed=11, out=None, src=None,
               **_):
    """One random case at a shape (random bytes: int8 values, or 0 .. 255 on A when A_UNS), the parameters as mapping.py
    gives them (extra keys ignored): every A slot with every B block (A_SLOTS >= 1), or one job per B block with its own
    rows (A_SLOTS = 0), the jobs queued back to back."""
    p = params(M, K, N, TN, CH, Q, A_SLOTS, B_SLOTS, TRANS_B, SHIFT, OW, A_UNS, CPW)
    rng = random.Random(seed)
    name = f"M{M}K{K}N{N}" + ("_pv" if A_SLOTS == 0 else "")
    return random_case(name, p, all_jobs(p), rng, out=out, src=src, period=job_period(p))


QK = params(64, 64, 16, 8, 4, 8, 2, 8, 1, 5, 0)      # the BERT-Tiny QK instance
PV = params(64, 16, 64, 32, 4, 8, 0, 8, 0, 0, 21, 1)  # the BERT-Tiny PV instance: the P bytes unsigned
PV_S = dict(PV, A_UNS=0)                              # the same shape with A as int8 (the module's default)


def fixed_cases():
    rng = random.Random(11)
    fails = 0
    # the two instances, jobs queued back to back: the period gate (<= 136)
    fails += random_case("qk", QK, all_jobs(QK), rng, period=job_period(QK))["wrong"]
    fails += random_case("pv", PV, all_jobs(PV), rng, period=job_period(PV))["wrong"]
    fails += random_case("pv_int8", PV_S, all_jobs(PV_S), rng, period=job_period(PV_S))["wrong"]
    # the copy width: CPW stream words of a B row per memory word, the copy in 8 / CPW cycles. The PV instance with
    # the half-row copy (131 cycles a job), a quarter and a whole row at once (129, 128: the copy inside the start
    # cycle); the QK instance (its B rows are columns) at CPW 2 and 8; the PV instance with 16 V blocks, as a head of
    # 256 tokens holds them
    for cpw in (2, 4, 8):
        pc = dict(PV, CPW=cpw)
        fails += random_case(f"pv_cpw{cpw}", pc, all_jobs(pc), rng, period=job_period(pc))["wrong"]
    for cpw in (2, 8):
        qc = dict(QK, CPW=cpw)
        fails += random_case(f"qk_cpw{cpw}", qc, all_jobs(qc), rng, period=job_period(qc))["wrong"]
    pv16 = dict(PV, B_SLOTS=16, CPW=2)
    fails += random_case("pv16_cpw2", pv16, all_jobs(pv16), rng, period=job_period(pv16))["wrong"]
    # the same starved and with jobs queued before their blocks have arrived (a block is complete only when its last
    # memory word is written), and a reset in the middle of a memory word of the load
    pc = dict(PV, CPW=2)
    fails += random_case("pv_cpw2_gaps", pc, [(0, b) for b in range(4)], rng, gaps=1)["wrong"]
    fails += random_case("pv_cpw2_early", pc, [(0, b) for b in range(4)], rng, early=1, gaps=1)["wrong"]
    fails += random_case("pv_cpw2_reset", pc, [(0, 0), (0, 1)], rng, reset_after=30)["wrong"]
    qc = dict(QK, CPW=2)
    fails += random_case("qk_cpw2_early", qc, all_jobs(qc), rng, early=1, gaps=1)["wrong"]
    fails += random_case("qk_cpw2_reset", qc, [(0, 0), (1, 1)], rng, reset_after=40)["wrong"]
    # the PV instance starved: rows arrive slower than the engine consumes them (a gap every third word), so it waits
    fails += random_case("pv_gaps", PV, [(0, b) for b in range(4)], rng, gaps=1)["wrong"]
    # the small shape in both modes (Q 4: a B row of N = 4 bytes is one word), the raw form above and below the sum width
    small_t1 = params(4, 8, 4, 2, 2, 4, 2, 2, 1, 5, 0)
    fails += random_case("small_t1", small_t1, [(0, 0), (0, 1), (1, 0), (1, 1), (1, 1), (0, 1)], rng, gaps=1)["wrong"]
    small_t0 = params(4, 8, 4, 2, 2, 4, 0, 2, 0, 0, 21)
    fails += random_case("small_t0", small_t0, [(0, 0), (0, 1), (0, 0), (0, 1)], rng, gaps=1)["wrong"]
    small_t0u = dict(small_t0, A_UNS=1)                     # the same with A unsigned, and in the slot mode with sat8
    fails += random_case("small_t0u", small_t0u, [(0, 0), (0, 1), (0, 0), (0, 1)], rng, gaps=1)["wrong"]
    small_t1u = dict(small_t1, A_UNS=1)
    fails += random_case("small_t1u", small_t1u, [(0, 0), (1, 1), (1, 0), (0, 1)], rng)["wrong"]
    # the small shapes with a whole B row per memory word (a row of 2 words, CPW 2: one copy cycle), back to back
    # and with gaps; a B row of 4 words at CPW 2 and 4 with one B slot and three
    small_c2 = dict(small_t1, CPW=2)
    fails += random_case("small_c2", small_c2, [(0, 0), (0, 1), (1, 0), (1, 1)], rng, period=job_period(small_c2))["wrong"]
    fails += random_case("small_c2_gaps", small_c2, [(0, 0), (1, 1), (1, 0), (0, 1)], rng, gaps=1)["wrong"]
    for cpw in (2, 4):
        w4 = params(4, 16, 4, 2, 2, 4, 1, 3, 1, 3, 0, 0, cpw)        # K 16 bytes in words of 4: RW 4
        fails += random_case(f"small_w4_c{cpw}", w4, [(0, 0), (0, 1), (0, 2), (0, 1), (0, 0)], rng,
                             period=job_period(w4))["wrong"]
        w4s = dict(params(4, 8, 16, 4, 2, 4, 0, 2, 0, 0, 20, 1, cpw))   # the streamed mode: N 16 bytes, RW 4
        fails += random_case(f"small_s4_c{cpw}", w4s, [(0, 0), (0, 1), (0, 0), (0, 1)], rng, gaps=1)["wrong"]
    small_a1 = params(4, 8, 4, 2, 2, 4, 1, 3, 1, 0, 12)     # one A slot, three B slots (the slot counter wraps at 3)
    fails += random_case("small_a1", small_a1, [(0, 0), (0, 1), (0, 2), (0, 1), (0, 0)], rng)["wrong"]
    # TN = N: one word per row (NT = 1), in both modes
    fails += random_case("tn_eq_n_t0", params(8, 16, 8, 8, 4, 8, 1, 2, 0, 5, 0), [(0, 0), (0, 1), (0, 1), (0, 0)], rng)["wrong"]
    fails += random_case("tn_eq_n_t1", params(8, 32, 8, 8, 4, 8, 2, 2, 1, 5, 0), [(0, 0), (1, 1), (0, 1), (1, 0)], rng)["wrong"]
    # jobs queued before their operands have arrived: the jobs wait for their slots
    fails += random_case("early_jobs", params(8, 16, 16, 8, 4, 8, 2, 4, 1, 5, 0), all_jobs(params(8, 16, 16, 8, 4, 8, 2, 4)),
                         rng, early=1, gaps=1)["wrong"]
    # extremes: A and B all -128 (the largest positive sum), all 127, and 127 x -128 (the most negative)
    M, K, N = QK["M"], QK["K"], QK["N"]
    fails += case("ext_neg_qk", QK, [const(M, K, -128)], [const(K, N, -128), const(K, N, 127)], [(0, 0), (0, 1)])["wrong"]
    fails += case("ext_pos_qk", QK, [const(M, K, 127)], [const(K, N, 127), const(K, N, -128)], [(0, 0), (0, 1)])["wrong"]
    M, K, N = PV["M"], PV["K"], PV["N"]
    fails += case("ext_neg_pv", PV, [const(M, K, -128), const(M, K, 127)], [const(K, N, -128), const(K, N, 127)],
                  [(0, 0), (0, 1)])["wrong"]
    fails += case("ext_pos_pv", PV, [const(M, K, 127), const(M, K, -128)], [const(K, N, 127), const(K, N, -128)],
                  [(0, 0), (0, 1)])["wrong"]
    # A unsigned at its rails: every P byte 255 (the byte of -1) times V all -128 (the most negative sum,
    # -16 x 255 x 128 = -522,240) and all 127 (the largest, 518,160); the same bytes with A as int8 give 2,048 / -2,032
    fails += case("ext_255_pv", PV, [const(M, K, -1), const(M, K, -1)], [const(K, N, -128), const(K, N, 127)],
                  [(0, 0), (0, 1)])["wrong"]
    fails += case("ext_m1_pv", PV_S, [const(M, K, -1), const(M, K, -1)], [const(K, N, -128), const(K, N, 127)],
                  [(0, 0), (0, 1)])["wrong"]
    # a reset in the middle of a job (40 cycles after it is taken: the copy done, the rows under way), then everything
    # again: the words after the reset must be exactly the two full jobs
    fails += random_case("reset_qk", QK, [(0, 0), (1, 1)], rng, reset_after=40)["wrong"]
    fails += random_case("reset_pv", PV, [(0, 0), (0, 1)], rng, reset_after=30)["wrong"]
    return fails


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in PARAMS:
        ap.add_argument(f"--{k}", type=int)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out")
    ap.add_argument("--src", help="the Verilog file holding dsp_dimm (default dsp/dimm.v)")
    a = ap.parse_args(argv)
    if a.src:
        global TEMPLATE
        TEMPLATE = Path(a.src).resolve()
    given = {k: getattr(a, k) for k in PARAMS if getattr(a, k) is not None}
    if given:
        need = ("M", "K", "N", "TN", "A_SLOTS", "B_SLOTS", "TRANS_B")
        if any(k not in given for k in need):
            ap.error("a shape needs " + ", ".join(f"--{k}" for k in need))
        p = params(**{**dict(CH=4, Q=8, SHIFT=5, OW=0, A_UNS=0, CPW=1), **given})
        r = shape_case(**p, seed=a.seed, out=a.out)
        print("PASS" if not r["wrong"] else f"FAIL: {r['wrong']} wrong words")
        return 1 if r["wrong"] else 0
    fails = fixed_cases()
    print("ALL PASS" if not fails else f"FAIL: {fails} wrong words")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
