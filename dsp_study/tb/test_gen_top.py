#!/usr/bin/env python3
"""test_gen_top.py — the VTR top of a block or a head (scripts/gen.py emit) and the layout of the RTL files.
The head with the output projection has the K and V block memories in it: its top has the token rows, the output rows
and the control as pins, each at its full width, and no memory port. A head file holds the modules of the head only,
and a launch file defines each module one time. No test starts a tool: emit() writes text only, under work/tmp.
Run: python3 tb/test_gen_top.py  (one line per test, exit 1 on a failure)."""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY / "scripts"))
import gen  # noqa: E402
import mapping  # noqa: E402

SHAPES = ("bert_tiny", "128x192x64", "bert_base")
# pin bits of the top of the head with the output projection: (variant, crossbar size) -> d_model 128, 192, 768
PIN_BITS = {("hybrid", "128x64"): (264, 456, 1544), ("dpe", "128x64"): (264, 456, 1544),
            ("hybrid", "512x128"): (264, 456, 1800), ("dpe", "512x128"): (264, 456, 1800),
            ("dsp", "128x64"): (453, 660, 2246)}


def pins_of(text: str, name: str) -> dict:
    """The pins of the top module `name`: pin -> (direction, bits)."""
    m = re.search(rf"module {name} \(\n(.*?)\n\);\n", text, re.S)
    out = {}
    for ln in m.group(1).split("\n"):
        d, w, n = re.fullmatch(r"\s*(input|output)\s+wire\s+(?:\[(\d+):0\]\s+)?(\w+),?", ln).groups()
        out[n] = (d, int(w) + 1 if w else 1)
    return out


def emit(variant: str, block: str, shape: str, size: str):
    """(top name, text) of a block at its mapping parameters, written under work/tmp."""
    R, C = mapping.parse_dpe(size)
    blk = mapping.resolve(block, shape, R, C)
    keep = gen.GEN
    tmp = STUDY / "work" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp) as d:
        gen.GEN = Path(d)
        try:
            r = gen.emit(variant, blk["block"], blk["size"], blk["point"], R, C, blk["variants"][variant]["params"])
            return r["top"], r["path"].read_text()
        finally:
            gen.GEN = keep


def t_head_top_has_the_data_and_the_control_pins_only():
    for (variant, size), want in PIN_BITS.items():
        for shape, bits in zip(SHAPES, want):
            name, text = emit(variant, "attention_o", shape, size)
            pins = pins_of(text, name)
            assert {"clk", "reset", "start", "busy", "done", "x_v", "x_d", "y_v", "y_d"} <= set(pins), (variant, size, sorted(pins))
            assert sum(w for _, w in pins.values()) == bits, (variant, size, shape, sum(w for _, w in pins.values()))
            wrapper = text[text.index(f"module {name} ("):]
            assert not re.search(r"^\s*reg\b", wrapper, re.M), (variant, size, shape)      # no fold register in the top
            assert not [n for n in pins if n.endswith("_n")], (variant, size, sorted(pins))


def t_hybrid_512x128_bert_base_pins():
    name, text = emit("hybrid", "attention_o", "bert_base", "512x128")
    pins = pins_of(text, name)
    assert pins["x_d"] == ("input", 1024) and pins["y_d"] == ("output", 768), pins


def t_the_fold_limit_is_as_before_after_a_head():
    w = gen.smoke.WIDE
    emit("dsp", "attention_o", "bert_base", "128x64")
    assert gen.smoke.WIDE == w and w == 2048, gen.smoke.WIDE
    assert gen.NO_FOLD == ("attention_o",)


def t_no_memory_port_in_the_rtl_or_the_mapping():
    """The K and V block memories are in the modules: no parameter EXT and no port xm_o or xm_i."""
    for variant in mapping.VARIANTS:
        for f in sorted((STUDY / variant).glob("*.v")):
            hit = re.findall(r"\bEXT\b|\bxm_[io]\b", f.read_text())
            assert not hit, (f.name, variant, sorted(set(hit)))
    assert not hasattr(mapping, "EXT")
    for size in ("128x64", "512x128"):
        R, C = mapping.parse_dpe(size)
        for shape in SHAPES:
            v = mapping.resolve("attention_o", shape, R, C)["variants"]
            assert not [k for k in mapping.VARIANTS if "EXT" in v[k]["params"]], (size, shape)
    for variant in mapping.VARIANTS:
        for block in ("attention_o", "attention", "dimm_qk", "dimm_pv"):
            name, text = emit(variant, block, "bert_tiny", "128x64")
            assert not [n for n in pins_of(text, name) if n.startswith("xm_")], (variant, block)
            assert "xm_o" not in text and "xm_i" not in text and ".EXT(" not in text, (variant, block)


def t_a_launch_file_defines_each_module_one_time():
    """A head file instantiates the modules of the block files: no module is in the launch file two times."""
    for variant in mapping.VARIANTS:
        for block in ("attention", "attention_o", "dimm_qk", "softmax", "proj"):
            name, text = emit(variant, block, "bert_tiny", "128x64")
            names = re.findall(r"^\s*module\s+(\w+)", text, re.M)
            assert len(names) == len(set(names)), (variant, block, sorted(n for n in set(names) if names.count(n) > 1))
            assert names[-1] == name


def t_a_head_file_holds_the_modules_of_the_head_only():
    """A head file holds the head's own modules (the glue between the kernels) and no module of a kernel file of its
    folder. nl.v is the separate EXP/LOG block: no head includes it, and hybrid/nl.v keeps its own copy of xpose."""
    own = dict(dpe={"att_ctrl", "att_head", "o_planes", "dpe_oproj", "dpe_attention_o"},
               hybrid={"xpose", "attn_core", "pack", "hybrid_attention", "o_rows", "hybrid_attention_o"},
               dsp={"attn_core", "dsp_attention", "o_rows", "dsp_attention_o"})
    for variant, want in own.items():
        got = set(re.findall(r"^\s*module\s+(\w+)", (STUDY / variant / "attention.v").read_text(), re.M))
        assert got == want, (variant, sorted(got ^ want))
        for f in ("proj.v", "dimm.v", "softmax.v"):
            other = set(re.findall(r"^\s*module\s+(\w+)", (STUDY / variant / f).read_text(), re.M))
            assert not got & other, (variant, f, sorted(got & other))
        head = (STUDY / variant / "attention.v").read_text().split("\n\n")[0]
        assert head.count("\n") + 1 <= 15, (variant, head.count("\n") + 1)


def t_the_hybrid_kernel_files_are_the_files_of_their_source_heads():
    """The user, 2026-11-16: the Hybrid head uses the projection kernel of the DPE-based head and the DIMM and softmax
    kernels of the DSP-only head, byte for byte. Its launch file has no rtl/ file of its own."""
    for copy, src in (("hybrid/proj.v", "dpe/proj.v"), ("hybrid/dimm.v", "dsp/dimm.v"),
                      ("hybrid/softmax.v", "dsp/softmax.v")):
        assert (STUDY / copy).read_bytes() == (STUDY / src).read_bytes(), (copy, src)
    s = gen.spec("hybrid", "attention_o")
    assert [p.relative_to(STUDY).as_posix() for p in s["deps"]] == ["hybrid/proj.v", "hybrid/softmax.v", "hybrid/dimm.v"]
    att = (STUDY / "hybrid" / "attention.v").read_text()
    for name in ("dpe_proj", "dsp_acam", ".NL("):                    # the modules and the parameter of the old head
        assert name not in att, name


def t_the_dpe_dimm_and_head_are_the_frozen_text():
    """dpe/dimm.v, and att_ctrl and att_head of dpe/attention.v, are the modules of rtl/vtr, with no edit."""
    module = re.compile(r"^module\s+(\w+)\b.*?^endmodule\b", re.M | re.S)
    rtl = {}
    for f in sorted((STUDY.parent / "rtl" / "vtr").glob("*.v")):
        rtl.update({m.group(1): m.group(0) for m in module.finditer(f.read_text())})
    dimm = {m.group(1): m.group(0) for m in module.finditer((STUDY / "dpe" / "dimm.v").read_text())}
    att = {m.group(1): m.group(0) for m in module.finditer((STUDY / "dpe" / "attention.v").read_text())}
    assert len(dimm) == 7 and all(dimm[n] == rtl[n] for n in dimm), sorted(n for n in dimm if dimm[n] != rtl.get(n))
    assert att["att_head"] == rtl["att_head"] and att["att_ctrl"] == rtl["att_ctrl"]


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((k, f) for k, f in globals().items() if k.startswith("t_")):
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as e:
            fails += 1
            print(f"FAIL {name}: {e}")
    sys.exit(1 if fails else 0)
