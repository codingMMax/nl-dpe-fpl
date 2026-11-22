#!/usr/bin/env python3
"""test_mapping_shapes.py — numeric head shapes on the command line (exp.md section 3; scripts/mapping.py head_name,
shapes_arg, resolve). Run: python3 tb/test_mapping_shapes.py  (prints one line per test, exit 1 on a failure)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import mapping  # noqa: E402


def raises(fn, *a) -> bool:
    try:
        fn(*a)
    except ValueError:
        return True
    return False


def t_named_numbers_keep_the_name():
    assert mapping.head_name("128x128x64") == "bert_tiny"
    assert mapping.head_name("256x768x64") == "vit_b_16"
    assert mapping.head_name("bert_base") == "bert_base"
    assert mapping.resolve("attention", "128x128x64", 128, 64)["size"] == "bert_tiny"


def t_new_numbers_are_registered_once():
    before = len(mapping.HEADS)
    assert mapping.head_name("512x192x64") == "512x192x64"
    assert mapping.head_name("512x192x64") == "512x192x64"
    assert len(mapping.HEADS) == before + 1
    h = mapping.HEADS["512x192x64"]
    assert (h["n"], h["d_model"], h["d"]) == (512, 192, 64)
    blk = mapping.resolve("attention", "512x192x64", 128, 64)
    assert blk["shape"] == dict(n=512, d_model=192, d=64) and blk["size"] == "512x192x64"


def t_bad_numbers_are_refused():
    for bad in ("0x128x64", "100x128x64", "128x130x64", "128x128x48", "128x0x64", "128x128x0", "128x128x4"):
        assert raises(mapping.head_name, bad), bad
    for other in ("128x128", "128x128x64x2", "-128x128x64", "exp", ""):      # not a head's numbers: passed through
        assert mapping.head_name(other) == other
    assert raises(mapping.resolve, "attention", "128x128", 128, 64)


def t_softmax_numbers_stay_standalone():
    blk = mapping.resolve("softmax", "64x128x64", 128, 64)
    assert blk["shape"] == dict(S=64, N=128, D=64) and blk["size"] == "s64n128d64"


def t_sweep_is_15_shapes_all_inside_the_core_domain():
    assert len(mapping.SWEEP) == 15 and len(set(mapping.SWEEP)) == 15
    names = mapping.shapes_arg("sweep")
    assert len(names) == 15 and names[0] == "bert_tiny" and "vit_b_16" in names and "2048x768x64" in names
    for R, C in ((128, 64), (512, 128)):
        for name in names:
            a = mapping.head(name, R, C)["blocks"]["attention"]["variants"]
            for v in mapping.VARIANTS:               # exp.md D8: the scores FIFO and the leads follow the sequence length
                assert a[v]["status"] == "ready", (R, C, name, v, a[v]["status"])
            assert a["hybrid"]["pv_cpw"] in (1, 2, 4, 8) and a["dsp"]["pv_cpw"] in (1, 2, 4, 8)
    # the crossbar and DSP counts do not move with n (exp.md section 4)
    for dm, xb, dsp in ((128, 218, 1057), (192, 221, 1441), (768, 233, 4897)):
        for n in (128, 256, 512, 1024, 2048):
            a = mapping.head(mapping.head_name(f"{n}x{dm}x64"), 128, 64)["blocks"]["attention"]["variants"]
            assert a["dpe"]["expected"]["dpe"] == xb and a["dsp"]["expected"]["dsp"] == dsp, (n, dm)


def t_shapes_arg_forms():
    mapping.head_name("512x128x64")                # a registered numeric shape does not join the default six
    assert len(mapping.shapes_arg(None)) == 6 and set(mapping.shapes_arg(None)) == mapping.SHAPE_NAMES
    assert mapping.shapes_arg("bert_tiny,256x192x64") == ["bert_tiny", "deit_t"]
    assert raises(mapping.shapes_arg, "bert_tiny,100x128x64")


def t_core_sizes():
    z = lambda v, n, R, C: mapping.core_sizes(v, n, 64, min(R, C) // 8, min(n, min(R, C)))      # noqa: E731
    # the heads simulated before the change keep their sizes: LEAD0 = LEAD, the scores FIFO at 256 words
    for v in ("hybrid", "dsp"):
        for n, lead in ((128, 64), (256, 120)):
            s = z(v, n, 128, 64)
            assert (s["LEAD"], s["LEAD0"], s["SFD"]) == (lead, lead, 256), (v, n, s)
    # long sequences: the FIFO holds the larger lead and one more block, a power of two
    for v in ("hybrid", "dsp"):
        for R, C in ((128, 64), (512, 128)):
            for n in (128, 256, 512, 1024, 2048):
                s = z(v, n, R, C)
                assert s["SFD"] & (s["SFD"] - 1) == 0 and s["SFD"] >= max(s["LEAD"], s["LEAD0"]) + s["T"]
                assert s["LEAD"] == s["LAG"] + 15 and s["LEAD0"] >= s["LEAD"] and s["LAGP"] <= mapping.PF_DEPTH
                assert v == "hybrid" or s["LEAD0"] == s["LEAD"]              # only the hybrid head's rows are slow
    assert z("hybrid", 2048, 128, 64)["LEAD0"] == 28 * 128 and z("hybrid", 2048, 128, 64)["SFD"] == 4096
    assert z("dsp", 512, 128, 64)["SFD"] == 512                              # 232 + 128 words do not fit in 256
    # a shape with no PV copy width stays outside
    assert mapping.core_guard("hybrid", 32, 32, 4, 32, 2) or mapping.core_pcw(32, 32, 4, 32, 2) != 0


def t_each_head_has_its_own_bkv():
    # exp.md D19: the DSP DIMM needs B_kv a multiple of Q = C / 8; the DPE-based head keeps 16 at each crossbar
    assert [mapping.bkv_dsp(q) for q in (4, 8, 16, 32)] == [16, 16, 16, 32]
    name = mapping.head_name("2048x128x64")
    for (R, C), bk, core in (((512, 64), 16, 289), ((512, 128), 16, 577), ((512, 256), 32, 1089)):
        hd = mapping.head(name, R, C)
        a = hd["blocks"]["attention_o"]["variants"]
        assert hd["bkv"] == dict(dpe=16, hybrid=bk, dsp=bk), (R, C, hd["bkv"])
        assert a["dpe"]["status"] == "ready" and a["dpe"]["params"]["BKV"] == 16          # the DPE-based head maps at each C
        assert a["hybrid"]["params"]["BKV"] == bk and a["hybrid"]["expected"]["dsp"] == core
        z = mapping.core_sizes("hybrid", 2048, 64, C // 8, min(2048, C))
        assert (z["BKV"], z["B"], z["T"]) == (bk, 2048 // bk, min(2048, C) * bk // (C // 8))
        # the Hybrid top gives the core an o_part FIFO of two blocks (hybrid/attention.v, OFD): 512 words at C = 256
        assert a["hybrid"]["status"] == "ready" and z["OFD"] == max(256, 2 * z["T"]), (R, C, a["hybrid"]["status"])
        assert mapping.core_sizes("dsp", 2048, 64, C // 8, min(2048, C))["OFD"] == 256        # the DSP-only top passes none


def t_dsp_only_top_splits_d_model_by_its_power_of_two():
    # dsp_attention_o (dsp/attention.v, exp.md D25): NI = the largest power of two that divides d_model, PO = the odd
    # factor; the old split (1 or 3 instances) stays for 128 to 768; 576 = 9 x 64; Q NI must be a multiple of d = 64
    for dm, ni in ((128, 128), (192, 64), (256, 256), (384, 128), (576, 64), (768, 256)):
        assert dm & -dm == ni and (dm // ni) % 2 == 1, dm
    for dm in (128, 192, 256, 384, 512, 576, 768):
        assert mapping.dsp_o_guard(dm, 64, 8) is None, dm
        a = mapping.head(mapping.head_name(f"2048x{dm}x64"), 128, 64)["blocks"]["attention_o"]["variants"]
        assert a["dsp"]["status"] == "ready" and a["hybrid"]["status"] == "ready", (dm, a["dsp"]["status"])
    for dm in (12, 20, 4 * 9):                     # NI = 4 < 8: Q NI is not a multiple of d
        assert "outside" in mapping.dsp_o_guard(dm, 64, 8), dm


def t_crossbar_tile_cells_come_from_the_arch():
    import arch
    import vtr
    assert vtr.xbar_cells(arch.both(128, 64)) == 6 and vtr.xbar_cells(arch.both(512, 128)) == 18
    assert raises(vtr.xbar_cells, Path(__file__))                            # a file with no wc tile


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
