#!/usr/bin/env python3
"""test_head_sweep.py — the result scripts of the sweep at n = 2048: scripts/collect.py (the records of the builds ->
one row for each point) and scripts/head_sweep.py (the rows at each n: the gain over the DSP-only head, its seed
range and its two parts).
Fake records and fake tables; no VTR, no simulator.
Run: python3 tb/test_head_sweep.py  (one line per test, exit 1 on a failure)."""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "scripts"))
import collect  # noqa: E402
import head_sweep as hs  # noqa: E402
import status  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="head_sweep_", dir=HERE.parent / "work" / "tmp"))
KEY = dict(top="t", arch="a")


def rec(fmax=100.0, rc=0, xbar=10, dsp=0, clb=1000, mem=20, io=50, size="512x128", device="100x100", key=KEY, bad=()):
    """A seed record as scripts/build.py writes it; bad: the names of the checks that fail."""
    checks = dict(flow=rc == 0, crossbars=True, dsps=True, no_folded_reset=True, headroom=True)
    for k in bad:
        checks[k] = False
    return dict(flow=dict(rc=rc, fmax_mhz=fmax, vpr_gib=10.0, wall_s=3600,
                          resources=dict(wc=xbar, dsp_top=dsp, clb=clb, memory=mem, io=io)),
                tiles=collect.tiles_of(size, xbar, dsp, clb, mem), device_use=dict(device=device, busiest="clb",
                busiest_util=0.88), expected=dict(dpe=xbar, dsp=dsp), checks=checks, ok=all(checks.values()), key=key)


def seed(state="valid", text="current", r="auto", **kw):
    return dict(state=state, text=text, rec=rec(**kw) if r == "auto" else r)


def stops(fn, *a) -> bool:
    try:
        fn(*a)
    except SystemExit:
        return True
    return False


def raises(fn, *a) -> bool:
    try:
        fn(*a)
    except ValueError:
        return True
    return False


def close(a, b, eps=1e-9) -> bool:
    return abs(a - b) <= eps * max(1.0, abs(b))


# ---- collect.py ------------------------------------------------------------------------------------------------------

def t_tiles_formula_at_each_crossbar():
    for size, a in (("64x64", 6), ("128x64", 6), ("256x64", 10), ("512x64", 18), ("512x128", 18), ("512x256", 36)):
        assert collect.tiles_of(size, 7, 3, 100, 5) == 100 + a * 7 + 12 + 10, size
    assert collect.tiles_of(collect.NO_XBAR, 0, 4897, 17531, 3642) == 44403          # DSP-only 576 (its record)
    assert collect.tiles_of("512x256", 220, 0, 64737, 878) == 74413                  # DPE-based 768 at 512x256


def t_merge_mean_min_max_of_the_valid_seeds():
    r = collect.merge("dpe", "512x128", 128, {11: seed(fmax=90.0), 13: seed(fmax=100.0), 17: seed(fmax=110.0)}, {})
    assert r["seeds"] == "11 13 17" and r["valid"] is True and r["done"] == 3, r
    assert (r["fmax_mhz"], r["fmax_min_mhz"], r["fmax_max_mhz"]) == (100.0, 90.0, 110.0), r
    assert r["fmax_seed_mhz"] == "90.000 100.000 110.000" and r["note"] == "" and r["accepted"] == "", r


def t_merge_accepted_seed_is_out_of_the_mean():
    s = {11: seed(fmax=99.1), 13: seed(fmax=90.9), 17: seed("accepted", rc=1, fmax=113.1)}
    r = collect.merge("dpe", "512x128", 576, s, {}, in_mean=())
    assert r["seeds"] == "11 13" and close(r["fmax_mhz"], 95.0) and r["done"] == 3, r      # the mean of 11 and 13
    assert r["accepted"] == "17" and "D27" in r["note"] and r["failed_gates"] == "seed 17: flow", r


def t_merge_an_extra_seed_is_out_of_the_mean_unless_named():
    s = {11: seed(fmax=99.0), 13: seed(fmax=91.0), 17: seed("accepted", rc=1)}
    for extra, want in (({19: rec(fmax=50.0)}, "19: 50.000 MHz"), ({19: None}, "19: no record"),
                        ({19: rec(rc=1)}, "19: failed (flow)"), ({19: rec(key=dict(top="x", arch="a"))}, "19: another text"),
                        ({23: rec(fmax=1.0), 19: rec(fmax=2.0)}, "19: 2.000 MHz; 23: 1.000 MHz")):
        r = collect.merge("dpe", "512x128", 576, s, extra, in_mean=())
        assert r["extra"] == want and r["fmax_mhz"] == 95.0 and r["seeds"] == "11 13", (want, r)
    r = collect.merge("dpe", "512x128", 384, {k: seed(fmax=90.0) for k in status.SEEDS}, {19: rec(fmax=200.0)})
    assert r["seeds"] == "11 13 17" and r["fmax_mhz"] == 90.0 and r["extra"] == "19: 200.000 MHz", r   # not named


def t_merge_the_named_extra_seed_is_in_the_mean():
    """D27 (the user, 2026-11-20): DPE-based 576 at 512x128 = the mean of seeds 11, 13 and the extra seed 19."""
    s = {11: seed(fmax=99.1), 13: seed(fmax=90.9), 17: seed("accepted", rc=1, fmax=113.1)}
    r = collect.merge("dpe", "512x128", 576, s, {19: rec(fmax=103.4), 23: rec(fmax=1.0)})
    assert r["seeds"] == "11 13 19" and close(r["fmax_mhz"], 97.8) and r["fmax_seed_mhz"] == "99.100 90.900 103.400", r
    assert (r["fmax_min_mhz"], r["fmax_max_mhz"], r["done"], r["accepted"]) == (90.9, 103.4, 3, "17"), r
    assert r["extra"] == "23: 1.000 MHz" and "seed 19" in r["note"], r                # 19 is in the mean, not listed
    other_rule, other_args = rec(), rec()
    other_rule["rule"], other_args["vpr_args"] = "another rule", ["--target_utilization", "0.5"]
    for bad in ({}, {19: None}, {19: rec(rc=1)}, {19: rec(bad=("headroom",))}, {19: rec(key=dict(top="x", arch="a"))},
                {19: other_rule}, {19: other_args}, {19: rec(clb=1001)}, {19: rec(device="101x101")}):
        assert stops(collect.merge, "dpe", "512x128", 576, s, bad), bad
    assert stops(collect.merge, "dpe", "512x128", 576, s, {13: rec()}, (13,))           # a plan seed is not an extra
    none = {k: seed("missing", text=None, r=None) for k in status.SEEDS}
    assert stops(collect.merge, "dpe", "512x128", 576, none, {19: rec()})              # no plan seed to compare with


def t_in_mean_names_points_of_the_plan_and_extra_seeds_only():
    plan = {(v, s, dm) for v, s in status.plan() for dm in status.planned(v, s)}
    assert status.IN_MEAN == {("dpe", "512x128", 576): (19,)}, status.IN_MEAN
    for k, ss in status.IN_MEAN.items():
        assert k in plan and ss and not set(ss) & set(status.SEEDS) and len(set(ss)) == len(ss), (k, ss)
        assert any(a[:3] == k for a in status.ACCEPTED), k                              # it stands for a failed seed


def t_merge_older_text_and_failed_seed_are_out_of_the_mean():
    s = {11: seed(fmax=80.0, size="64x64"), 13: seed(text="older", fmax=500.0, size="64x64"),
         17: seed("failed", rc=1, fmax=400.0, size="64x64")}
    r = collect.merge("hybrid", "64x64", 256, s, {})
    assert r["seeds"] == "11" and r["fmax_mhz"] == 80.0 and r["done"] == 1, r
    assert "seed 13: a record of an older text" in r["note"] and "seed 17: failed, not in the mean" in r["note"], r


def t_merge_running_and_missing_seeds():
    s = {11: seed(fmax=80.0, size="512x256"), 13: seed("running", r=None), 17: seed("missing", text=None, r=None)}
    r = collect.merge("dpe", "512x256", 128, s, {})
    assert r["done"] == 1 and r["fmax_mhz"] == 80.0, r
    assert "seed 13: the build runs" in r["note"] and "seed 17: no run yet" in r["note"], r
    r = collect.merge("dpe", "512x256", 128, {k: seed("missing", text=None, r=None) for k in status.SEEDS}, {})
    assert r["valid"] is False and r["seeds"] == "" and r["done"] == 0 and "tiles" not in r, r


def t_merge_with_no_valid_seed_has_no_fmax_but_its_counts():
    r = collect.merge("dpe", "512x128", 128, {k: seed("failed", rc=1) for k in status.SEEDS}, {})
    assert r["valid"] is False and r["fmax_mhz"] is None and r["tiles"] is not None and r["done"] == 0, r


def t_merge_stops_on_a_broken_gate():
    ok = lambda **kw: {11: seed(), 13: seed(**kw), 17: seed()}                      # noqa: E731
    assert stops(collect.merge, "dpe", "512x128", 128, ok(clb=1001), {})              # counts differ between seeds
    assert stops(collect.merge, "dpe", "512x128", 128, ok(device="101x101"), {})      # devices differ
    bad = rec()
    bad["tiles"] += 1
    assert stops(collect.merge, "dpe", "512x128", 128, {11: dict(state="valid", text="current", rec=bad)}, {})
    worse = rec()
    worse["expected"] = dict(dpe=11, dsp=0)                                           # the crossbar count gate
    assert stops(collect.merge, "dpe", "512x128", 128, {11: dict(state="valid", text="current", rec=worse)}, {})
    for f in (0.0, -5.0, float("nan"), float("inf"), None):
        assert stops(collect.merge, "dpe", "512x128", 128, {11: seed(fmax=f)}, {}), f


# ---- head_sweep.py: the builds file ----------------------------------------------------------------------------------

def table(rows: list) -> Path:
    p = TMP / f"builds_{len(list(TMP.glob('builds_*')))}.csv"
    collect.write(rows, p)
    return p


def brow(head="DPE-based", size="512x128", dm=128, each=(90.0, 100.0, 110.0), tiles=1000, done=3, n=2048, **kw):
    r = dict(head=head, dpe_size=size, n=n, d_model=dm, d=64, seeds="11 13 17", done=done, valid=bool(each), note="",
             tiles=tiles, fmax_mhz=round(sum(each) / len(each), 3) if each else None,
             fmax_seed_mhz=" ".join(f"{x:.3f}" for x in each), fmax_min_mhz=min(each) if each else None,
             fmax_max_mhz=max(each) if each else None)
    r.update(kw)
    return r


def t_builds_reads_a_good_table():
    b = hs.builds(table([brow(), brow(dm=192, each=(), tiles=None, done=1)]))
    assert b[("DPE-based", "512x128", 128)] == dict(tiles=1000, fmax=100.0, fmax_lo=90.0, fmax_hi=110.0, done=3, note="")
    assert b[("DPE-based", "512x128", 192)]["fmax"] is None and b[("DPE-based", "512x128", 192)]["done"] == 1


def t_builds_refuses_bad_tables():
    for rows in ([brow(), brow()],                                       # two rows for one point
                 [brow(n=128)],                                          # a build at another n
                 [brow(fmax_mhz=101.0)],                                 # not the mean of its seeds
                 [brow(fmax_min_mhz=95.0)],                              # not the lowest seed
                 [brow(each=(0.0, 100.0))],                              # a seed with no Fmax
                 [brow(tiles=0)],                                        # no tiles
                 [brow(each=(), fmax_mhz=100.0)]):                       # an Fmax with no seed
        assert raises(hs.builds, table(rows)), rows


# ---- head_sweep.py: the rows -----------------------------------------------------------------------------------------

def fake(dms=(128,), sizes=None, skip=(), **over):
    """A builds dict and a cycle dict for the heads of the plan at the given d_model values. over: (head, size, dm)
    -> the values that change."""
    b, dpe = {}, {}
    for dm in dms:
        for head, size in hs.SERIES:
            if sizes and head != hs.DSP and size not in sizes:
                continue
            b[(head, size, dm)] = dict(tiles=1000, fmax=100.0, fmax_lo=90.0, fmax_hi=110.0, done=3, note="")
            for n in hs.SEQ:
                if head == hs.DPE and (size, n, dm) not in skip:
                    dpe[(size, n, dm)] = 5000 + n
    for k, v in over.items():
        b[k].update(v)
    return b, dpe


def sweep(b, dpe, dms=(128,)):
    keep = hs.DMODEL, hs.SERIES
    hs.DMODEL = dms
    hs.SERIES = tuple(x for x in keep[1] if x[0] == hs.DSP or any(k[:2] == x for k in b))
    try:
        return hs.points(b, dpe)
    finally:
        hs.DMODEL, hs.SERIES = keep


def t_gain_is_the_dsp_adp_over_the_head_adp():
    b, dpe = fake(sizes=("512x128",))
    b[(hs.DPE, "512x128", 128)].update(tiles=3000, fmax=50.0, fmax_lo=40.0, fmax_hi=60.0)
    rows = sweep(b, dpe)
    assert len(rows) == 3 * len(hs.SEQ), len(rows)
    for n in hs.SEQ:
        ref = next(r for r in rows if r["head"] == hs.DSP and r["n"] == n)
        r = next(r for r in rows if r["head"] == hs.DPE and r["n"] == n)
        c_ref = hs.cycles(hs.DSP, hs.NO_XBAR, n, 128, dpe)
        assert r["cycles"] == 5000 + n and close(r["adp_tiles_us"], 3000 * (5000 + n) / 50.0), r
        assert close(r["gain"], (1000 * c_ref / 100.0) / (3000 * (5000 + n) / 50.0)), r
        assert close(r["gain_hi"], (1000 * c_ref / 90.0) / (3000 * (5000 + n) / 60.0)), r            # favors the head
        assert close(r["gain_lo"], (1000 * c_ref / 110.0) / (3000 * (5000 + n) / 40.0)), r
        assert r["gain_lo"] < r["gain"] < r["gain_hi"] and close(r["inf_s_tile"], 1e6 / r["adp_tiles_us"]), r
        assert close(r["gain"], r["inf_s_tile"] / ref["inf_s_tile"]), r          # the throughput per area over DSP-only
        assert close(r["area_gain"], 1000 / 3000) and close(r["time_gain"], (c_ref / 100.0) / ((5000 + n) / 50.0)), r
        assert close(r["gain"], r["area_gain"] * r["time_gain"]), r
        assert (ref["gain"], ref["area_gain"], ref["time_gain"], ref["status"]) == (1.0, 1.0, 1.0, "ok"), ref


def t_the_dsp_only_head_is_the_reference_at_each_crossbar():
    b, dpe = fake()
    rows = sweep(b, dpe)
    assert len(rows) == 13 * len(hs.SEQ), len(rows)
    for n in hs.SEQ:
        ref = next(r for r in rows if r["head"] == hs.DSP and r["n"] == n)
        for r in (r for r in rows if r["n"] == n and r["head"] != hs.DSP):
            assert close(r["gain"], ref["adp_tiles_us"] / r["adp_tiles_us"]), r
    assert {(r["head"], r["dpe_size"]) for r in rows} == set(hs.SERIES)


def t_a_missing_cycle_record_gives_no_cycles_only_there():
    b, dpe = fake(sizes=("512x256",), skip=(("512x256", 2048, 128),))
    rows = sweep(b, dpe)
    gone = [r for r in rows if r["status"] == "no cycles"]
    assert [(r["head"], r["n"]) for r in gone] == [(hs.DPE, 2048)], gone
    assert gone[0]["gain"] is None and gone[0]["time_gain"] is None and gone[0]["us"] is None and gone[0]["fmax_mhz"] == 100.0
    assert all(r["status"] == "ok" for r in rows if r is not gone[0])


def t_no_fmax_is_running_or_unavailable():
    for done, want in ((1, "running"), (3, "unavailable")):
        b, dpe = fake(sizes=("64x64",))
        b[(hs.HYB, "64x64", 128)].update(fmax=None, fmax_lo=None, fmax_hi=None, done=done)
        rows = sweep(b, dpe)
        bad = [r for r in rows if r["head"] == hs.HYB]
        assert all(r["status"] == want and r["gain"] is None and r["area_gain"] is None and r["us"] is None
                   for r in bad), bad
        assert all(r["status"] == "ok" for r in rows if r["head"] != hs.HYB)


def t_a_running_reference_marks_its_d_model():
    b, dpe = fake(sizes=("64x64",))
    b[(hs.DSP, hs.NO_XBAR, 128)].update(done=2)
    rows = sweep(b, dpe)
    assert all(r["status"] == "running" and r["gain"] is not None for r in rows if r["head"] != hs.DSP), rows
    b[(hs.DSP, hs.NO_XBAR, 128)].update(fmax=None, fmax_lo=None, fmax_hi=None)
    rows = sweep(b, dpe)
    assert all(r["gain"] is None and r["area_gain"] is None and r["adp_tiles_us"] is not None
               for r in rows if r["head"] != hs.DSP)


def t_a_point_missing_from_the_builds_file_stops():
    b, dpe = fake(sizes=("64x64",))
    del b[(hs.DPE, "64x64", 128)]
    keep = hs.SERIES
    hs.SERIES = ((hs.DSP, hs.NO_XBAR), (hs.HYB, "64x64"), (hs.DPE, "64x64"))
    try:
        assert raises(hs.points, b, dpe)
    finally:
        hs.SERIES = keep


def t_adp_and_per_area_refuse_bad_values():
    assert hs.adp(None, 1, 1) is None and hs.adp(1, None, 1) is None and hs.adp(1, 1, None) is None
    for a in ((0, 1, 1), (1, 0, 1), (1, 1, 0), (1, 1, -2), (1, 1, float("nan")), (-1, 5, 5)):
        assert raises(hs.adp, *a), a
    assert hs.per_area(None) is None and close(hs.per_area(250.0), 4000.0)
    for a in (0.0, -1.0, float("nan"), float("inf")):
        assert raises(hs.per_area, a), a


def t_density_is_the_flops_times_the_throughput_per_area():
    assert close(hs.density(128, 128, 1.0), 12.582912)        # 4 x 128^2 x 64 + 8 x 128 x 128 x 64 FLOPs, in M
    assert close(hs.density(2048, 768, 2.0), 2 * (4 * 2048 ** 2 * 64 + 8 * 2048 * 768 * 64) / 1e6)
    assert close(hs.density(1, 1, 1e6, d=1), 12.0)            # the smallest head: 4 + 8 FLOPs
    assert hs.density(128, 128, None) is None
    for a in ((128, 128, 0.0), (128, 128, -1.0), (128, 128, float("nan")), (128, 128, float("inf")), (0, 128, 1.0),
              (128, 0, 1.0), (128, 128, 1.0, 0)):
        assert raises(hs.density, *a), a
    assert close(hs.dimm_share(128, 64), 50.0) and close(hs.dimm_share(2048, 768), 100 * 2048 / (2048 + 1536))


def t_break_even_interpolates_log_gain_in_d_model():
    xs = [128, 192, 256, 384, 576, 768]
    g = [0.5, 0.8, 1.6, 2.0, 3.0, 4.0]
    want = 192 + 64 * -math.log(0.8) / (math.log(1.6) - math.log(0.8))
    assert close(hs.break_even(xs, g), want) and 192 < want < 256, hs.break_even(xs, g)
    assert hs.break_even(xs, [0.5, 1.0, 2, 3, 4, 5]) == 192.0                       # exactly 1 at a sweep value
    assert hs.break_even(xs, [1.0, 2, 3, 4, 5, 6]) == "below" and hs.break_even(xs, [1.03, 0.9, 2, 2, 2, 2]) == "below"
    assert hs.break_even(xs, [0.1, 0.2, 0.3, 0.4, 0.5, 0.99]) == "never"
    assert hs.break_even(xs, [0.5, 1.2, 0.8, 2, 2, 2]) == 128 + 64 * -math.log(0.5) / (math.log(1.2) - math.log(0.5))
    assert hs.break_even(xs, [0.5, None, 2, 2, 2, 2]) is None                       # a gap: no answer
    assert close(hs.break_even([1, 2], [1e-6, 1e6]), 1.5)                          # the log middle
    for xs_, ys in (([1, 1], [0.5, 2]), ([2, 1], [0.5, 2]), ([1], [0.5]), ([1, 2, 3], [0.5, 2]),
                    ([1, 2], [0.0, 2]), ([1, 2], [-1.0, 2]), ([1, 2], [float("nan"), 2]), ([1, 2], [0.5, float("inf")])):
        assert raises(hs.break_even, xs_, ys), (xs_, ys)


def t_the_plan_has_390_rows_once_each():
    b, dpe = fake(dms=hs.DMODEL)
    rows = hs.points(b, dpe)
    keys = [(r["head"], r["dpe_size"], r["d_model"], r["n"]) for r in rows]
    assert len(rows) == 390 == len(set(keys)), len(rows)
    for r in rows:                                 # each gain is a number, inside its seed range, = area x time
        assert not math.isnan(r["gain"]) and r["gain_lo"] <= r["gain"] <= r["gain_hi"], r
        assert close(r["gain"], r["area_gain"] * r["time_gain"]), r
    assert all(r["gain"] == 1.0 for r in rows if r["head"] == hs.DSP)
    for r in rows:                                 # the two columns of chart 3 (D30)
        f = hs.flops(r["n"], r["d_model"], hs.D)
        assert close(r["mflop_s_tile"], (f["dimm"] + f["proj"]) * r["inf_s_tile"] / 1e6), r
        assert close(r["dimm_share"], 100.0 * r["n"] / (r["n"] + 2 * r["d_model"])), r
    assert set(hs.COLS) <= set(rows[0]) and not {"adp_vs_dsp", "ratio_lo", "ratio_hi"} & set(hs.COLS)
    for head in (hs.DPE, hs.HYB):                  # each break-even of the fake plan is a value, an edge or a word
        for size in hs.SIZES:
            for n in hs.SEQ:
                s = sorted((r for r in rows if (r["head"], r["dpe_size"], r["n"]) == (head, size, n)),
                           key=lambda r: r["d_model"])
                v = hs.break_even([r["d_model"] for r in s], [r["gain"] for r in s])
                assert v in ("below", "never") or 128 <= v <= 768, v


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((k, v) for k, v in globals().items() if k.startswith("t_")):
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as e:
            fails += 1
            print(f"FAIL {name}: {e}")
        except (Exception, SystemExit) as e:        # noqa: BLE001  (a crash or a stop is a failure of the test)
            fails += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if fails else 0)
