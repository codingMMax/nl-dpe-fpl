#!/usr/bin/env python3
"""test_accuracy_page.py: the checks of scripts/accuracy_page.py (exp.md D44): the summary of the records (mean,
smallest and largest error; the ratio of the largest to the smallest error of dpe, dsp-draft and hybrid-draft; a missing
record), and the page (its data has a value for each record). Run: python3 tb/test_accuracy_page.py  (one line per test, exit 1 on a failure)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE.parent))
import accuracy as acc  # noqa: E402
import accuracy_page as ap  # noqa: E402


def records(seeds=(11, 13, 17), drop=(), model="bert-tiny", dm=128, n=256, floor=None):
    """Relative errors: dpe 10 + s/10 at each size; dsp-draft 2 lower (no crossbar); hybrid-draft 1 above or below dpe
    by turns; hybrid-full 5 higher."""
    out = []
    for i, s in enumerate(seeds):
        base = 10 + s / 10
        rows = [("dpe", size, base) for size in ap.SIZES] + [("dsp-draft", "", base - 2), ("dsp-full", "", base - 6)]
        rows += [("hybrid-draft", size, base + (1 if i % 2 == 0 else -1)) for size in ap.SIZES]
        rows += [("hybrid-full", size, base + 5) for size in ap.SIZES]
        if floor is not None:                                           # the floor and INT8 records (D46)
            rows += [("floor", "", floor)]
        for impl, size, e in rows:
            if (impl, s) not in drop:
                out.append(dict(model=model, dm=dm, n=n, d=64, seed=s, impl=impl, crossbar=size,
                                sqnr=-20 * math.log10(e / 100), rel=e / 100, cosine=1.0))
    return out


def t_summary():
    s = ap.summarize(records())
    assert s["seeds"] == [11, 13, 17] and set(s["sizes"]) == set(ap.SIZES)
    assert s["models"] == [dict(id="bert-tiny", name="BERT-Tiny", dm=128, ns=[256], native=None)]
    for size in ap.SIZES:
        (p,) = s["sizes"][size]
        e = p["err"]["dpe"]
        v = [10 + x / 10 for x in (11, 13, 17)]
        assert math.isclose(e["mean"], sum(v) / 3) and math.isclose(e["lo"], min(v)) and math.isclose(e["hi"], max(v))
        h = sum(x + (1 if i % 2 == 0 else -1) for i, x in enumerate(v)) / 3                    # hybrid-draft
        assert set(p["err"]) == set(ap.IMPLS)
        assert math.isclose(p["ratio"], max(e["mean"], h) / (e["mean"] - 2))                     # dsp-draft is the smallest
        assert math.isclose(p["bits"], math.log2(p["ratio"])) and p["bits"] > 0                 # the error precision bits
        assert math.isclose(p["err"]["dsp-draft"]["mean"], e["mean"] - 2)                       # the DSP head: one value for each size


def t_models_and_lengths():
    # two models, in the order of d_model; each has its own lengths; a point belongs to its model
    r = records(model="smollm-135m", dm=576, n=2048) + records(model="smollm-135m", dm=576, n=128) \
        + records(model="deit-t", dm=192, n=197) + records(model="other", dm=64, n=128)
    s = ap.summarize(r)
    assert [m["native"] for m in s["models"]] == [None, None, None]                         # no record says it
    assert [(m["id"], m["name"], m["dm"], m["ns"]) for m in s["models"]] == [
        ("other", "other", 64, [128]), ("deit-t", "DeiT-T", 192, [197]), ("smollm-135m", "SmolLM-135M", 576, [128, 2048])]
    pts = s["sizes"]["512x256"]
    assert [(q["model"], q["n"]) for q in pts] == [("other", 128), ("deit-t", 197), ("smollm-135m", 128), ("smollm-135m", 2048)]
    assert all(set(q["err"]) == set(ap.IMPLS) and q["ratio"] > 1 for q in pts)


def t_native_length():
    # the native length comes from the records; an older record of the model has none (its n is native)
    old = records(model="bert-base", dm=768, n=512)
    new = [dict(r, native=512) for r in records(model="bert-base", dm=768, n=2048)]
    (m,) = ap.summarize(old + new)["models"]
    assert m["native"] == 512 and m["ns"] == [512, 2048]
    assert ap.summarize(old)["models"][0]["native"] is None


def t_added_error():
    # the floor 6 %: the added error of each run is sqrt(e^2 - 36); an error below the floor gives 0
    s = ap.summarize(records(floor=6.0) + records(seeds=(19,), floor=6.0, n=128))
    p = s["sizes"]["512x256"][1]                                        # n = 256, 3 runs
    v = [10 + x / 10 for x in (11, 13, 17)]
    assert math.isclose(p["floor"], 6.0) and math.isclose(p["err"]["dpe"]["total"], sum(v) / 3)
    added = [math.sqrt(e * e - 36) for e in v]
    assert math.isclose(p["err"]["dpe"]["mean"], sum(added) / 3) and math.isclose(p["err"]["dpe"]["lo"], min(added))
    assert math.isclose(p["err"]["dsp-full"]["mean"], sum(math.sqrt(max((e - 6) ** 2 - 36, 0)) for e in v) / 3)
    big = max(p["err"][k]["mean"] for k in ap.COMPARED)
    assert math.isclose(p["bits"], math.log2(big / min(p["err"][k]["mean"] for k in ap.COMPARED)))
    s = ap.summarize(records(floor=99.0))                               # each error below the floor: added 0, no ratio
    (p,) = s["sizes"]["128x64"]
    assert p["err"]["dpe"]["mean"] == 0 and p["ratio"] is None and p["bits"] is None
    (p,) = ap.summarize(records())["sizes"]["128x64"]                    # no floor record: the error itself
    assert p["floor"] is None and math.isclose(p["err"]["dpe"]["mean"], p["err"]["dpe"]["total"])


def t_pareto():
    assert ap.pareto(1, 1, 2, 2) == "better" and ap.pareto(1, 2, 1, 3) == "better"         # cheaper and more accurate; equal ADP
    assert ap.pareto(3, 3, 2, 2) == "worse" and ap.pareto(2, 3, 2, 2) == "worse"
    assert ap.pareto(1, 3, 2, 2) == "trade-off" and ap.pareto(3, 1, 2, 2) == "trade-off"
    assert ap.pareto(2, 2, 2, 2) == "same"


def t_pareto_points():
    # ADP: dpe 100 at 128x64 and 50 at 512x256; dsp-draft 80 (no crossbar); hybrid-draft 20 and 10
    adp = {("dpe", "128x64", 128, 256): 100.0, ("dpe", "512x256", 128, 256): 50.0, ("dsp-draft", "", 128, 256): 80.0,
           ("hybrid-draft", "128x64", 128, 256): 20.0, ("hybrid-draft", "512x256", 128, 256): 10.0}
    s = ap.summarize(records(floor=6.0), adp)
    for size, ref in (("128x64", 100.0), ("512x256", 50.0)):
        (p,) = s["sizes"][size]
        c, e0 = p["pareto"], p["err"]["dpe"]["mean"]
        assert set(c) == {"dsp-draft", "hybrid-draft"}
        assert math.isclose(c["dsp-draft"]["x"], 80 / ref) and math.isclose(c["dsp-draft"]["y"], p["err"]["dsp-draft"]["mean"] / e0)
        assert c["dsp-draft"]["verdict"] == ("better" if ref == 100.0 else "trade-off")           # 80 > 50 at 512x256
        assert p["adp_dpe"] == ref                                                               # the values of dpe on the panel
    (p,) = ap.summarize(records(floor=6.0))["sizes"]["128x64"]
    assert p["pareto"] == {} and p["adp_dpe"] is None                                             # no ADP: no point
    s = ap.summarize(records(floor=6.0, model="deit-t", dm=192, n=197), {("dpe", "128x64", 192, 197): 1.0})
    assert s["sizes"]["128x64"][0]["pareto"] == {}                                               # an ADP point is missing
    s = ap.summarize(records(floor=6.0, n=512), adp)                                             # ADP at n = 256 only
    assert all(p["adp_dpe"] is None and p["pareto"] == {} for pts in s["sizes"].values() for p in pts)


def t_load_adp():
    path = HERE.parent / "work" / "tmp" / "test_adp.csv"
    path.write_text("head,dpe_size,n,d_model,d,status,adp_tiles_us\nDSP-only,none,128,128,64,ok,893685\n"
                    "Hybrid,128x64,128,128,64,ok,200\nDPE-based,512x256,2048,768,64,ok,3.5e6\nHybrid,64x64,128,128,64,fail,\n"
                    "Other,128x64,128,128,64,ok,1\n")
    assert ap.load_adp(path) == {("dsp-draft", "", 128, 128): 893685.0, ("hybrid-draft", "128x64", 128, 128): 200.0,
                                 ("dpe", "512x256", 768, 2048): 3.5e6}


def t_missing_record():
    s = ap.summarize(records(drop={("hybrid-draft", 13)}))
    (p,) = s["sizes"]["128x64"]
    assert math.isclose(p["err"]["hybrid-draft"]["mean"], (11.1 + 11.7) / 2 + 1)               # the mean of the runs it has
    s = ap.summarize([r for r in records() if r["impl"] != "dsp-full"])
    (p,) = s["sizes"]["128x64"]
    assert "dsp-full" not in p["err"] and p["ratio"] is not None                                # only its own value goes
    s = ap.summarize([r for r in records() if r["impl"] != "dsp-draft"])
    assert s["sizes"]["128x64"][0]["ratio"] is None and s["sizes"]["128x64"][0]["bits"] is None   # none with a head missing


def bits(q):
    """The bits of a Shift of the model: its largest code, and a sign bit if it is signed."""
    return int(math.log2(q.hi + 1)) + (1 if q.lo < 0 else 0)


def t_precision_matches_the_models():
    # each cell of the table (exp.md D49) against the model objects of accuracy.py, at R x C = 128 x 64; the input of a
    # stage is the output of the stage before it
    t = ap.precision()
    assert list(t) == list(ap.STAGES) and all(len(c) == len(ap.IMPLS) + 2 and c[0] == (ap.REF, ap.REF) for c in t.values())
    cell = {s: dict(zip(ap.IMPLS, c[2:])) for s, c in t.items()}
    proj, qk, sm, pv, op = ap.STAGES
    fl = [c[1] for c in t.values()]                                  # the floor: 8 bits in, float64 inside, 8 bits out
    assert fl[0] == (8, ap.REF) and fl[-1] == (ap.REF, 8) and all(f == (ap.REF, ap.REF) for f in fl[1:-1])
    X, w = acc.data(64, 128, 64, 1)
    q = {k: acc.q8(v) for k, v in w.items()}
    Y = acc.floor(X, w)
    assert np.array_equal(Y, acc.floor(acc.q8(X), q))                    # it reads only the 8-bit X and weights
    step = np.abs(Y).max() / 127
    assert np.allclose(Y / step, np.rint(Y / step)) and np.abs(Y / step).max() <= 127 + 1e-9   # an 8-bit Y
    assert np.abs(Y - acc.truth(acc.q8(X), q)["Y"]).max() <= step / 2 + 1e-12            # float64 inside: one rounding
    part = lambda v, k: v[k] if isinstance(v, dict) else v  # noqa: E731
    _, w = acc.data(64, 128, 64, 1)
    heads = dict(zip(ap.IMPLS, (acc.dpe(w, 128, 64), acc.dsp_draft(w), acc.dsp_full(w), acc.hybrid_draft(w, 128, 64),
                                acc.hybrid_full(w, 128, 64))))
    for impl, a in heads.items():
        c = {s: cell[s][impl] for s in ap.STAGES}
        assert c[qk][0] == part(c[proj][1], "Q, K") and c[sm][0] == c[qk][1] and c[op][0] == c[pv][1], impl
        assert part(c[pv][0], "P") == part(c[sm][1], "log P" if impl == "dpe" else "P")
        assert part(c[pv][0], "V") == part(c[proj][1], "V") and c[proj][0] == 8 and c[op][1] == 8
        if isinstance(a.q, acc.CrossbarGemm):
            assert impl not in ap.NO_CROSSBAR and a.q.out is None and a.v.out is None    # one crossbar: the 8-bit ADC
            assert c[proj][1] == 8
        else:
            assert (part(c[proj][1], "Q, K"), part(c[proj][1], "V")) == (bits(a.q.out), bits(a.v.out))
            assert bits(a.k.out) == bits(a.q.out) and bits(a.o.out) == 8
        if isinstance(a.softmax, acc.FullSoftmax):
            assert a.qk.out is None and c[qk][1] == acc.fp.score_bits(a.softmax.head)
            assert c[sm][1] == acc.fp.PB and c[pv][1] == 8 + a.softmax.o_frac          # o_frac bits below the step of V
        else:
            assert c[qk][1] == bits(a.qk.out) == 8 and c[pv][1] == bits(a.softmax.out) == 8
            assert part(c[sm][1], "log P") == 8
        assert (impl == "dpe") == isinstance(a.pv, acc.CrossbarPV) == (c[sm][1] == {"log P": 8})
    html = ap.precision_html(t)                                      # bold exactly for more than 8 bits
    vals = [b for c in t.values() for io in c for v in io for b in (v.values() if isinstance(v, dict) else [v])]
    assert html.count("<b>") == sum(isinstance(b, int) and b > 8 for b in vals) == 12
    assert html.count("→") == len(ap.STAGES) * (len(ap.IMPLS) + 2)
    assert html.index(f"{ap.REF} reference") < html.index("<th class=\"num\">floor") < html.index("<th class=\"num\">dpe")


def t_page():
    s = ap.summarize(records())
    html = ap.page(s)
    data = json.loads(html.split("const DATA = ", 1)[1].split(";\n", 1)[0])
    assert data == json.loads(json.dumps(s))
    assert html.startswith("<title>Attention Head Accuracy</title>") and "/*DATA*/" not in html
    assert sum(len(p["err"]) for pts in data["sizes"].values() for p in pts) == len(ap.SIZES) * 5   # each record has its value
    assert set(data["sizes"]) == {"128x64", "512x256"}                                       # the two crossbars of the page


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
