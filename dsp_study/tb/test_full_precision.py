#!/usr/bin/env python3
"""test_full_precision.py: the tests of the full-precision stage (exp.md D40): the reference dsp/full_precision/ref.py,
the two drivers, the simulation models of the two new DSP modes and the DSP cell gate. The checks of the RTL are the
`sim` steps of the drivers; this file runs one small case of each kernel.
Run: python3 dsp_study/tb/test_full_precision.py"""
from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import json
import random
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY / "scripts"))
import vtr  # noqa: E402


def load(path: Path, name: str):
    """A driver by its path: the two drivers have the file name of scripts/run.py."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fp = load(STUDY / "dsp" / "full_precision" / "run.py", "fp_run_dsp")
hy = load(STUDY / "hybrid" / "full_precision" / "run.py", "fp_run_hybrid")
ref, pb = fp.ref, fp.ref.pb


def raises(fn, *args, exc=ValueError, **kw) -> bool:
    try:
        fn(*args, **kw)
    except exc:
        return True
    return False


def printed(fn, *args, **kw) -> tuple:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fn(*args, **kw)
    return rc, buf.getvalue()


def t_the_expected_values_of_the_smoke_circuit():
    zero = {k: 0 for k, _ in fp.FIELDS}
    assert fp.smoke_expected(zero) == (0, 0)
    lo = {k: -(1 << (w - 1)) for k, w in fp.FIELDS}
    hi = {k: (1 << (w - 1)) - 1 for k, w in fp.FIELDS}
    assert fp.smoke_expected(lo) == (0, (1 << 52) - (1 << 35))               # 4 x 2^35 wraps the 37 bits of the chain
    assert fp.smoke_expected(hi) == (4 * (2 ** 17 - 1) * (2 ** 18 - 1), (2 ** 26 - 1) ** 2 + 2 ** 35 - 1)
    one = dict(zero, a0=-1, b0=1, x=-1, y=1, z=0)                             # a sign flip in one product
    assert fp.smoke_expected(one) == ((1 << 37) - 1, (1 << 64) - 1)
    assert fp.smoke_expected(dict(zero, a3=3, b3=-5, x=7, y=-9, z=-100)) == ((1 << 37) - 15, (1 << 64) - 163)
    vec = fp.smoke_vectors(16)
    assert vec[0] == lo and vec[1] == hi and vec[3] == zero and len(vec) == 16
    assert all(lo[k] <= v[k] <= hi[k] for v in vec for k in lo)               # each value fits its port
    assert vec == fp.smoke_vectors(16) and vec[4:] != fp.smoke_vectors(16, seed=14)[4:]
    assert raises(fp.smoke_vectors, 3) and raises(fp.smoke_vectors, 0)
    assert sum(w for _, w in fp.FIELDS) == 238                                # the vector of tb_fp_smoke.v


def t_the_simulation_models_of_the_two_dsp_modes():
    with tempfile.TemporaryDirectory(dir=STUDY / "work" / "tmp") as d:
        (r, text) = printed(fp.sim_modes, out=Path(d), n=40)
        assert r["words"] == 40 and r["wrong"] == 0, text
        assert "40 words of s and m, 0 wrong" in text
        out = [ln.split() for ln in (Path(d) / "out.txt").read_text().splitlines()]
        assert int(out[0][0], 16) == 0 and int(out[0][1], 16) == (1 << 52) - (1 << 35)   # the lowest operands
        assert int(out[3][0], 16) == 0 and int(out[3][1], 16) == 0                        # the zero vector
        assert len({tuple(o) for o in out}) >= 38                                         # the outputs follow the inputs
        assert (Path(d) / "iverilog.log").exists()
        assert raises(fp.iverilog, "no_such_top", [fp.TB / "int_sop_2.v"], Path(d) / "bad", exc=SystemExit)


def t_the_dsp_cell_gate_counts_the_three_modes():
    with tempfile.TemporaryDirectory(dir=STUDY / "work" / "tmp") as d:
        d = Path(d)
        cells = [".subckt int_sop_4 a=b", ".subckt int_sop_2 a=b", ".subckt mult_add_int_27x27 a=b", ".subckt int_sop_2 c=d",
                 ".subckt int_sop_40 a=b", ".subckt mult_add_int_18x19 a=b", "# .subckt int_sop_2", ".subckt dpe a=b",
                 ".latch a b re clk 0", ".subckt single_port_ram a=b"]
        (d / "top.abc.blif").write_text("\n".join(cells) + "\n")
        (d / "top.raw.abc.blif").write_text(".subckt int_sop_4 a=b\n" * 9)                # not the netlist of the gate
        g = vtr.gates(d)
        assert (g["dsp_cells"], g["dpe_cells"], g["latches"], g["ram_atoms"]) == (4, 1, 1, 1), g
        (d / "top.abc.blif").write_text(".subckt int_sop_4 a=b\n.subckt int_sop_4 c=d\n")  # a head of today: no change
        assert vtr.gates(d)["dsp_cells"] == 2
        (d / "top.abc.blif").write_text(".model top\n.end\n")
        assert vtr.gates(d)["dsp_cells"] == 0
    with tempfile.TemporaryDirectory(dir=STUDY / "work" / "tmp") as d:
        assert vtr.gates(Path(d)) == {}                                                   # no netlist: no count


def t_the_dry_smoke_starts_no_flow_and_the_command_line():
    with tempfile.TemporaryDirectory(dir=STUDY / "work" / "tmp") as d:
        rc, text = printed(fp.vtr_smoke, True, root=Path(d))
        assert rc == 0 and "top fp_smoke" in text and "expected {'dpe': 0, 'dsp': 3}: 1 flow run" in text, text
        assert "no flow started" in text and "original_auto.xml" in text
        arch = [ln.split()[1] for ln in text.splitlines() if ln.strip().startswith("arch ")][0]
        assert Path(arch).is_absolute() and Path(arch).exists()                           # VTR gets an absolute path
        assert sorted(p.name for p in Path(d).iterdir()) == ["fp_smoke.v"]                # no elaboration, no flow folder
        text = (Path(d) / "fp_smoke.v").read_text()
        assert text.count("int_sop_2 u") == 2 and text.count("mult_add_int_27x27 um") == 1
        assert ".chainin(link)" in text and text.count(".chainin(") == 1                  # the first chainin is open
        assert "scanin" not in text.split("module fp_smoke")[1]                           # a scan pin has no general route
    for bad in ([], ["sim"], ["sim", "nothing"], ["vtr"], ["vtr", "128x64"], ["build"]):
        with contextlib.redirect_stderr(io.StringIO()):
            assert raises(fp.main, bad, exc=SystemExit), bad


def t_the_words_of_the_testbenches():
    assert fp.pack([1, -1, 0, -128], 8) == 0x8000ff01 and fp.unpack(0x8000ff01, 4, 8) == [1, -1, 0, -128]
    assert fp.pack([131071, 0], 17) == 131071 and fp.unpack(131071, 2, 17) == [-1, 0]      # an unsigned word reads signed
    rng = random.Random(1)
    for bits in (2, 8, 13, 17, 29, 32):
        v = [rng.randint(-(1 << (bits - 1)), (1 << (bits - 1)) - 1) for _ in range(7)] + [-(1 << (bits - 1)), (1 << (bits - 1)) - 1]
        assert fp.unpack(fp.pack(v, bits), len(v), bits) == v, bits
        assert raises(fp.pack, [1 << bits], bits) and raises(fp.pack, [-(1 << (bits - 1)) - 1], bits)
    assert fp.load_words(list(range(16)), 8) == [fp.pack([2 * w, 2 * w + 1], 8) for w in range(8)]
    assert raises(fp.load_words, list(range(12)), 8) and raises(fp.load_words, [], 8)
    assert fp.hexword("ff") == 255 and fp.hexword("xx") is None and fp.hexword("0z1") is None


def t_the_projection_reference():
    assert [ref.sat(v, 8) for v in (-129, -128, 0, 127, 128, 10 ** 9)] == [-128, -128, 0, 127, 127, 127]
    assert ref.sat(4096, 13) == 4095 and ref.sat(-4097, 13) == -4096 and raises(ref.sat, 0, 0)
    assert [ref.clog2(n) for n in (1, 2, 3, 64, 65)] == [0, 1, 2, 6, 7] and raises(ref.clog2, 0)
    assert (ref.QB, ref.VB, ref.OB_DSP, ref.PB, ref.KE) == (13, 8, 16, 17, 12)                 # the widths of D39
    assert ref.proj_form("qk", 128) == dict(AB=8, CB=13, SHIFT=2) and ref.proj_form("v", 128) == dict(AB=8, CB=8, SHIFT=7)
    assert ref.proj_form("out", 64) == dict(AB=16, CB=8, SHIFT=14) and ref.proj_form("qk", 16)["SHIFT"] == 0
    assert raises(ref.proj_form, "k", 128)
    rng = random.Random(2)
    X, W = ref.rnd(5, 16, rng), ref.rnd(16, 3, rng)
    for shift, cb in ((0, 13), (4, 8), (14, 8), (30, 2)):
        want = np.clip((np.array(X) @ np.array(W)) >> shift, -(1 << (cb - 1)), (1 << (cb - 1)) - 1)
        assert ref.proj(X, W, shift, cb) == want.tolist(), (shift, cb)
    assert ref.proj([[-128] * 4], [[-128]] * 4, 0, 13) == [[4095]] and ref.proj([[127] * 4], [[-128]] * 4, 0, 13) == [[-4096]]
    assert ref.proj([[-1, 0]], [[1], [5]], 1, 8) == [[-1]]                                        # the shift is a floor
    for bad in (([], W, 0, 8), (X, [], 0, 8), ([[1, 2]], W, 0, 8), (X, W, -1, 8), (X, [[1, 2], [3]], 0, 8)):
        assert raises(ref.proj, *bad)
    part = ref.rnd(50, 50, rng, 8, 3)                                                             # 5 bits
    assert min(map(min, part)) >= -16 and max(map(max, part)) <= 15 and min(map(min, part)) < -8
    u = ref.urnd(50, 50, rng, 17)
    assert min(map(min, u)) >= 0 and max(map(max, u)) < 1 << 17 and max(map(max, u)) > 1 << 16


def t_the_dimm_reference():
    assert ref.dimm_form("qk_hyb") == dict(AB=8, BB=8, A_UNS=0, OW=22) and ref.dimm_form("qk_dsp") == dict(AB=13, BB=13, A_UNS=0, OW=32)
    assert ref.dimm_form("pv") == dict(AB=17, BB=8, A_UNS=1, OW=29) and ref.dimm_form("pv", 32)["OW"] == 30
    assert raises(ref.dimm_form, "qk")
    rng = random.Random(3)
    A, B = ref.rnd(4, 8, rng, 13), ref.rnd(8, 5, rng, 13)
    assert ref.dimm(A, B, 32) == (np.array(A) @ np.array(B)).tolist()
    assert ref.dimm([[-4096] * 64], [[-4096]] * 64, 32) == [[1 << 30]]                           # the largest QK^T sum fits
    assert ref.dimm([[-4096] * 64], [[-4096]] * 64, 31) == [[-(1 << 30)]]                        # one bit less: it wraps
    top = (1 << 17) - 1
    assert ref.dimm([[top] * 16], [[-128]] * 16, 29) == [[-16 * top * 128]]                      # the most negative PV sum
    assert ref.dimm([[top] * 16], [[-128]] * 16, 28) != [[-16 * top * 128]]
    for bad in (([], B, 32), (A, [], 32), ([[1]], B, 32), (A, B, 0)):
        assert raises(ref.dimm, *bad)
    assert fp.dimm_period(fp.dimm_params("qk_dsp", 64, 64, 16, 8)) == 135 and fp.dimm_period(dict(fp.dimm_params("pv", 64, 16, 64, 32, TRANS_B=0), CPW=2)) == 131


def t_the_table_of_the_exp_unit_is_in_the_rtl():
    text = ref.nl_table_text()
    rows = re.findall(r"8'h([0-9a-f]{2}): exp27 = 27'h([0-9a-f]{7});", text)
    t = pb.exp_table(17)
    assert len(rows) == 256 and [int(a, 16) for a, _ in rows] == list(range(256))
    for i, (_, v) in enumerate(rows):
        v = int(v, 16)
        assert v & 0x3ffff == int(t[i]) and v >> 18 == int(t[i] - t[i + 1]), i
    assert text.startswith("module nl_table") and text.rstrip().endswith("endmodule")
    for f in ("dsp/full_precision/softmax.v", "dsp/full_precision/nl.v", "hybrid/full_precision/softmax.v"):
        assert text in (STUDY / f).read_text(), f                                                 # the generated module
    assert "module nl_table" not in (STUDY / "hybrid/full_precision/nl.v").read_text()         # the crossbar unit: no table


def t_the_softmax_parameters_follow_the_model():
    c = ref.softmax_cfg("hybrid", 64, 16, 2048, 64, 64)
    assert (c["SB"], c["OB"], c["OW"], c["LN"], c["SO"], c["LCB"], c["FS"]) == (22, 8, 29, 11, 9, 10, 28), c
    assert (c["CSH"], c["CC"], c["CE"], c["Q"], c["TO"]) == (1, 36933, 17, 8, 32), c
    c = ref.softmax_cfg("dsp", 64, 16, 2048, 64, 64)
    assert (c["SB"], c["OB"], c["SO"], c["LCB"], c["FS"], c["CSH"]) == (32, 16, 9, 14, 24, 11), c
    c = ref.softmax_cfg("dsp", 64, 16, 128, 64, 64)                                              # fewer keys: a finer reciprocal
    assert (c["LN"], c["SO"], c["LCB"], c["FS"]) == (7, 5, 17, 27), c
    assert ref.softmax_cfg("hybrid", 256, 32, 2048, 64, 256)["OW"] == 30                          # 32 keys in a block
    assert ref.score_bits("hybrid") == 22 and ref.score_bits("dsp") == 32 and ref.score_bits("dsp", 16) == 30
    assert ref.softmax_cfg("hybrid", 16, 8, 32, 16, 16)["SB"] == 20 and ref.softmax_cfg("hybrid", 16, 8, 32, 16, 16, 22)["SB"] == 22
    for bad in (("dsp", 64, 16, 100, 64, 64), ("dsp", 64, 16, 2048, 64, 60), ("dsp", 64, 24, 2048, 64, 64), ("x", 64, 16, 128, 64, 64)):
        assert raises(ref.softmax_cfg, *bad), bad
    for n in (32, 128, 1024, 2048, 4096):                                 # the localparams of attn_core and of dsp_softmax
        ln = pb.log2n(n)
        for head, ob in (("hybrid", 8), ("dsp", 16)):
            c = ref.softmax_cfg(head, 16, 16, n, 16, 16)
            go = 17 + 8 + ln - 27 if 17 + 8 + ln > 27 else 0
            lca = ob + 2 if ob + 2 < 25 - ln else 25 - ln
            lcb = lca if lca < 17 else 17
            assert (c["SO"], c["LCB"], c["FS"]) == (go, lcb, lcb - 1 - (ob - 8) - go + 17 + ln), (n, head, c)
            assert c["SO"] == pb.accum(32, n, 17)[1] and lcb + 1 + ln <= 26 and c["FS"] + ob <= 52
    for sb in range(18, 41):                                              # the exp scale that attn_core derives from SB
        assert pb.conv_consts(pb.rho(sb, 12), 12, 17) == (max(0, sb - 21), 36933, 17 if sb > 21 else sb - 4), sb
    assert abs(ref.score_lsb_per_nat(22) - 2 ** 21 / 50) < 1e-9


def t_the_softmax_reference_is_the_model_of_precision_bounds():
    rng = np.random.default_rng(4)
    for head, n in (("hybrid", 128), ("dsp", 128), ("dsp", 2048)):
        cfg = ref.softmax_cfg(head, 8, 16, n, 6, 64, ref.score_bits(head))
        nat = ref.score_lsb_per_nat(cfg["SB"])
        B = n // 16
        s = np.rint(rng.normal(0, 3 * nat, (B, 8, 16))).astype(np.int64)
        V = rng.integers(-128, 128, (n, 6))
        P = ref.softmax(s, np.zeros((B, 8, 6), dtype=np.int64), cfg)["P"]
        op = np.stack([P[b] @ V[b * 16:(b + 1) * 16] for b in range(B)])
        r = ref.softmax(s, op, cfg)
        l, o = pb.softmax_pv(s.transpose(1, 0, 2).reshape(8, n), V, 17, 12, pb.rho(cfg["SB"], 12), cfg["SO"])
        assert (r["l"] == l).all() and (r["o"] == o).all(), (head, n)                              # the same recurrence
        assert (r["O"] == pb.final_scale(l, o, cfg["SO"], cfg["OB"] - 8, cfg["LCB"], cfg["OB"], 17, cfg["LN"])).all()
        assert (r["P"] >= 0).all() and r["P"].max() == (1 << 17) - 1 and (r["alpha"][0] == 1 << 17).all()
        fl = pb.float_o(s.transpose(1, 0, 2).reshape(8, n), V, pb.rho(cfg["SB"], 12), 12)
        assert np.abs(r["O"] / 2.0 ** (cfg["OB"] - 8) - fl).max() < (0.7 if head == "hybrid" else 0.1), (head, n)
    cfg = ref.softmax_cfg("hybrid", 8, 16, 32, 6, 64, 22)
    eq = ref.softmax(np.full((2, 8, 16), 7), np.full((2, 8, 6), -128 * 16 * ((1 << 17) - 1)), cfg)   # each key at the maximum
    assert (eq["l"] == 32 * ((1 << 17) - 1)).all() and (eq["O"] == -128).all() and (eq["alpha"] == 1 << 17).all()
    one = np.full((2, 8, 16), -(1 << 21))                                                         # one key far over the others
    one[1, :, 3] = (1 << 21) - 1
    r = ref.softmax(one, np.zeros((2, 8, 6), dtype=np.int64), cfg)
    assert (r["alpha"][1] == 0).all() and (r["l"] == (1 << 17) - 1).all() and (r["P"][1].sum(1) == (1 << 17) - 1).all()
    for bad in ((np.zeros((2, 8, 15)), np.zeros((2, 8, 6))), (np.zeros((3, 8, 16)), np.zeros((3, 8, 6))),
                (np.zeros((2, 8, 16)), np.zeros((2, 8, 5))), (np.zeros((2, 7, 16)), np.zeros((2, 7, 6))),
                (np.full((2, 8, 16), 1 << 21), np.zeros((2, 8, 6)))):
        assert raises(ref.softmax, *bad, cfg), [x.shape for x in bad]


def t_the_core_and_the_head_references():
    rng = random.Random(5)
    for head in ("dsp", "hybrid"):
        qb = ref.QK_BITS[head]
        Qm, Km, Vm = ref.rnd(32, 16, rng, qb), ref.rnd(32, 16, rng, qb), ref.rnd(32, 16, rng, 8)
        r = ref.core(Qm, Km, Vm, head, 32, 16, 16, 16, 16)
        assert r["O"].shape == (32, 16) and r["g"]["RB"] == 2 and r["cfg"]["SB"] == 2 * qb + 4
        sc = np.array(Qm) @ np.array(Km).T                                                        # run 1, by the model directly
        l, o = pb.softmax_pv(sc[16:], np.array(Vm), 17, 12, pb.rho(2 * qb + 4, 12), r["cfg"]["SO"])
        want = pb.final_scale(l, o, r["cfg"]["SO"], r["cfg"]["OB"] - 8, r["cfg"]["LCB"], r["cfg"]["OB"], 17, 5)
        assert (r["O"][16:] == want).all(), head
        e = np.abs(r["O"] / 2.0 ** (r["cfg"]["OB"] - 8) - ref.float_core(Qm, Km, Vm, head, 32, 16)).max()
        assert e < (0.7 if head == "hybrid" else 0.05), (head, e)
        assert raises(ref.core, Qm[:31], Km, Vm, head, 32, 16, 16, 16, 16)
        big = [row[:] for row in Qm]
        big[0][0] = 1 << (qb - 1)
        assert raises(ref.core, big, Km, Vm, head, 32, 16, 16, 16, 16)                            # a value outside its width
    p, X, W3, Wo = ref.head_data("dsp", 32, 64, 32)
    r = ref.head("dsp", p, X, W3, Wo)
    xw = np.array(X) @ np.array(W3[0])
    assert r["Q"] == np.clip(xw >> 1, -4096, 4095).tolist()                                       # log2 64 - 5 = 1
    assert r["V"] == np.clip((np.array(X) @ np.array(W3[2])) >> 6, -128, 127).tolist()
    assert r["Y"] == np.clip((np.array(r["O"]) @ np.array(Wo)) >> 13, -128, 127).tolist()         # log2 32 + 8
    assert max(abs(v) for row in r["O"] for v in row) > 255, "O of the DSP-only head has 16 bits"
    h = ref.head("hybrid", *ref.head_data("hybrid", 32, 64, 32)[0:1], X, W3, Wo)
    trunc8 = lambda m: (((m & 0xff) ^ 0x80) - 0x80).tolist()                                    # noqa: E731
    assert h["Q"] == trunc8(xw) and h["Y"] == trunc8(np.array(h["O"]) @ np.array(Wo))             # the low byte of the crossbar
    assert max(abs(v) for row in h["O"] for v in row) <= 128
    assert raises(ref.head, "dpe", p, X, W3, Wo)
    for m in ("proj", "dimm", "softmax", "core", "head"):
        assert len(ref.show(m).splitlines()) >= 8, m
    assert raises(ref.show, "nothing")


def t_one_small_case_of_each_kernel_in_iverilog():
    rng = random.Random(6)
    with tempfile.TemporaryDirectory(dir=STUDY / "work" / "tmp") as d, contextlib.redirect_stdout(io.StringIO()):
        d = Path(d)
        p = fp.proj_params("out", 4, 16, 8, 4, CH=2)
        r = fp.proj_case("p", p, ref.rnd(4, 16, rng, 16, 2), ref.rnd(16, 8, rng, 8, 1), out=d / "p")
        assert (r["words"], r["wrong"], r["events"]) == (8, 0, True), r
        q = fp.dimm_params("qk_dsp", 4, 8, 4, 2, CH=2, Q=4, B_SLOTS=2)
        r = fp.dimm_case("d", q, [ref.rnd(4, 8, rng, 13) for _ in range(2)], [ref.rnd(8, 4, rng, 13) for _ in range(2)],
                         [(0, 0), (1, 1)], out=d / "d")
        assert (r["jobs"], r["words"], r["wrong"]) == (2, 16, 0), r
        cfg = ref.softmax_cfg("dsp", 16, 8, 32, 16, 16, 32)
        s = np.rint(np.random.default_rng(7).normal(0, 2 * ref.score_lsb_per_nat(32), (4, 16, 8))).astype(np.int64)
        r = fp.softmax_case("s", cfg, s, V=np.random.default_rng(8).integers(-128, 128, (32, 16)), out=d / "s")
        assert (r["words_p"], r["words_o"], r["wrong"]) == (256, 64, 0), r
        r = fp.nl_case("n", [0, 1, 4095, 4096, 70000, 131071, 73728, 73727], out=d / "n")
        assert (r["words"], r["wrong"], r["latency"]) == (1, 0, 4), r
        assert raises(fp.nl_case, "n", [1, 2, 3], out=d / "n2")
        sh = dict(NSEQ=32, D=32, BKV=16, R=128, C=64)
        for head, src in (("dsp", None), ("hybrid", hy.CORE_SRC)):                               # each folder's files
            qb = ref.QK_BITS[head]
            r = fp.core_case("c", head, sh, ref.rnd(32, 32, rng, qb), ref.rnd(32, 32, rng, qb), ref.rnd(32, 32, rng, 8),
                             rate=4, src=src, out=d / f"c_{head}")
            assert (r["words"], r["wrong"], r["events"], r["under"], r["over"]) == (64, 0, True, [0, 0, 0], [0, 0, 0]), r


def t_the_command_lines_of_the_two_drivers():
    rc, text = printed(fp.main, ["ref", "proj"])
    assert rc == 0 and "form qk" in text and "form out" in text
    rc, text = printed(hy.main, ["ref", "core"])
    assert rc == 0 and "hybrid head" in text and "float64" in text
    assert hy.CORE_SRC[0].parent == STUDY / "hybrid" / "full_precision" and all(f.exists() for f in hy.HEAD_SRC)
    assert sorted(fp.SIMS) == ["core", "dimm", "head", "modes", "nl", "proj", "softmax"]
    for drv, bad in ((fp, ["ref", "nothing"]), (fp, ["sim", "all"]), (hy, ["sim", "proj"]), (hy, ["ref"]), (hy, [])):
        with contextlib.redirect_stderr(io.StringIO()):
            assert raises(drv.main, bad, exc=SystemExit), bad


def t_the_build_step_keeps_the_top_and_counts_the_dsps():
    assert [fp.dsp_count(v, dm, 64, 32 if sz == "512x256" else 16, *map(int, sz.split("x")), False)["total"] for v, sz, dm in fp.POINTS] \
        == [1313, 6433, 289, 289, 1089, 1089]                                                    # the counts of today's builds
    new = [fp.dsp_count(v, dm, 64, 32 if sz == "512x256" else 16, *map(int, sz.split("x"))) for v, sz, dm in fp.POINTS]
    assert [n["total"] for n in new] == [1834, 8234, 426, 426, 1634, 1634], new
    assert new[0] == dict(proj=768, oproj=512, qk=256, pv=256, softmax=42, total=1834)
    assert new[4] == dict(proj=0, oproj=0, qk=512, pv=1024, softmax=98, total=1634) and raises(fp.dsp_count, "dpe", 128, 64, 16, 128, 64)
    build = fp.scripts_build()
    gen = build.run.gen
    files = dict(gen.FILES), dict(gen.STUDY_DEPS)
    with tempfile.TemporaryDirectory(dir=STUDY / "work" / "tmp") as d:
        for variant, size, dm in (("dsp", "128x64", 128), ("hybrid", "512x256", 768)):
            s = fp.vtr_source(variant, size, dm, Path(d) / "new" / variant)
            today = build.source(variant, size, dm, Path(d) / "today" / variant)
            assert s["top"] == today["top"] and s["arch"] == today["arch"] and s["expected"]["dpe"] == today["expected"]["dpe"]
            assert s["expected"]["dsp"] == s["dsps"]["total"] > today["expected"]["dsp"] == s["dsps_today"]["total"]
            a, b = Path(today["path"]).read_text(), Path(s["path"]).read_text()
            top = re.compile(rf"^module {s['top']}\b.*?^endmodule", re.M | re.S)
            assert top.search(a).group(0) == top.search(b).group(0), f"{variant}: the top (pins and instance) is today's"
            assert f"{variant}/full_precision/attention.v" in b and f"{variant}/full_precision/softmax.v" in b
            assert "mult_add_int_27x27" in b and "mult_add_int_27x27" not in a
        rc, text = printed(fp.vtr_build, "hybrid", "128x64", 128, True, root=Path(d) / "run")
        assert rc == 0 and "expected: 5 crossbars, 426 DSPs" in text and "1 synthesis and 3 VPR runs" in text, text
        assert "no flow starts" in text and not list((Path(d) / "run").rglob("vtr.json"))         # a dry run: no record
        rc, text = printed(fp.table, root=Path(d) / "run")                                         # no build: each point says so
        assert rc == 0 and text.count("no build") == 6 and "dsp 768" in text and "hybrid 128 512x256" in text, text
        assert "DPE-based head of the page" not in text                                            # no build: no second part
        for seed, fmax, ok in ((11, 50.0, True), (13, 100.0, True), (17, 900.0, False)):           # a seed that failed: not in the mean
            f = build.status.seed_dir("hybrid", "512x256", 128, seed, Path(d) / "run") / "vtr.json"
            f.parent.mkdir(parents=True)
            f.write_text(json.dumps(dict(ok=ok, tiles=20000, flow=dict(fmax_mhz=fmax, resources=dict(dsp_top=1634)))))
        rc, text = printed(fp.table, root=Path(d) / "run")
        base, cyc = fp.dpe_adp()[("512x256", 128)], fp.new_cycles("hybrid", 128, "512x256")
        want = 20000 * cyc["new"] / 75.0 / base                                                    # the mean of the 2 valid seeds
        assert rc == 0 and text.count("no build") == 5 and "2 of 3 valid" in text, text
        assert f"hybrid 128 512x256       512x256     0.114 -> {want:.3f}" in text, text
    with open(STUDY / "results" / "attention_sweep.csv") as fh:                                    # the ADP is that of the page's table
        rows = [r for r in csv.DictReader(fh) if r["head"] == "DPE-based" and r["n"] == "2048" and r["adp_tiles_us"]]
    base = fp.dpe_adp()
    assert len(rows) == len(base) >= 12 and ("none", 128) not in base
    assert all(abs(base[(r["dpe_size"], int(r["d_model"]))] / float(r["adp_tiles_us"]) - 1) < 1e-4 for r in rows)
    assert (dict(gen.FILES), dict(gen.STUDY_DEPS)) == files, "the generator has today's files again"
    # the cycles: the counter model of today's head with the terms of the new RTL gives each simulation of 2026-11-24
    assert fp.cycle_terms("hybrid", 128) == dict(run_more=13, lat_more=0, o_vpd=4)
    assert fp.cycle_terms("dsp", 128) == dict(run_more=20, lat_more=1, o_vpd=2) and fp.cycle_terms("dsp", 2048)["run_more"] == 17
    cyc = fp.new_cycles("hybrid", 128, "128x64", 128)                                              # `sim head` of each driver
    assert (cyc["today"], cyc["new"], cyc["runs"], cyc["starved"]) == (4240, 4266, 2, 0), cyc
    cyc = fp.new_cycles("dsp", 128, "128x64", 128)
    assert (cyc["today"], cyc["new"], cyc["runs"], cyc["starved"]) == (7467, 7490, 2, 0), cyc
    import dsp_cycles                                                                              # `sim core` of each driver
    for (v, n, dd, R, C, rate, spread), want in {("dsp", 128, 64, 128, 64, 8, 0): 3603, ("dsp", 128, 16, 128, 64, 2, 0): 3170,
                                                 ("dsp", 128, 64, 512, 256, 8, 0): 2105, ("hybrid", 128, 64, 128, 64, 10, 0): 3714,
                                                 ("hybrid", 32, 32, 128, 64, 10, 1): 727, ("hybrid", 256, 64, 128, 64, 10, 0): 10860,
                                                 ("hybrid", 128, 64, 512, 256, 10, 0): 2351}.items():
        t = fp.cycle_terms(v, n, dd)
        assert dsp_cycles.core_cycles(n, dd, R, C, rate, 0, spread, t["run_more"], t["lat_more"])["cycles"] == want, (v, n, dd)
    assert dsp_cycles.core_cycles(128, 64, 128, 64, 8)["cycles"] == 3562                           # today's core: no new term
    for v, sz, dm in fp.POINTS:                                                                    # n = 2048: under 0.1 % more
        big = fp.new_cycles(v, dm, sz)
        assert 0 < big["new"] - big["today"] < 0.001 * big["today"] and big["starved"] == 0, (v, sz, dm, big)
    page = fp.page_points()
    assert all(k in page for k in fp.POINTS) and float(page[("dsp", "128x64", 128)]["tiles"]) == 13558


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((k, v) for k, v in globals().items() if k.startswith("t_")):
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as e:
            fails += 1
            print(f"FAIL {name}: {e}")
    sys.exit(1 if fails else 0)
