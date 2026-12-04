#!/usr/bin/env python3
"""test_build_gate.py — the memory gate before each VPR seed (exp.md D26; scripts/build.py need_gib, reserved_gib,
wait_for_memory). Fake build folders in a temporary folder, a fake lock, free memory and VPR memory; no VTR.
Run: python3 tb/test_build_gate.py  (one line per test, exit 1 on a failure)."""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import build  # noqa: E402
import status  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="gate_", dir=Path(__file__).resolve().parent.parent / "work" / "tmp"))


def bdir(name: str, device: str | None = None, peaks: dict | None = None, rule: str = status.RULE) -> Path:
    bd = TMP / name
    bd.mkdir(parents=True, exist_ok=True)
    if device:
        (bd / "size").mkdir(exist_ok=True)
        (bd / "size" / "size.json").write_text(json.dumps(dict(sized=dict(device=device))))
    for seed, g in (peaks or {}).items():
        (bd / str(seed)).mkdir(exist_ok=True)
        (bd / str(seed) / "vtr.json").write_text(json.dumps(dict(rule=rule, flow=dict(vpr_gib=g))))
    return bd


def close(a, b) -> bool:
    return abs(a - b) < 1e-6


def t_need_from_the_device():
    assert close(build.need_gib(bdir("n1", "681x681"), "dsp"), 1.5e-4 * 681 * 681)          # DSP-only 768: 69.6 GiB
    assert close(build.need_gib(bdir("n2", "224x224"), "dpe"), 2.0e-4 * 224 * 224)
    assert close(build.need_gib(bdir("n3", "1x1"), "hybrid"), 1.5e-4)                       # the smallest device
    assert build.need_gib(bdir("n4"), "dsp") is None                                         # no sizing yet: no gate


def t_need_from_the_seeds_that_ended():
    bd = bdir("p1", "413x413", {11: 22.09, 13: 21.5})
    assert close(build.need_gib(bd, "dsp"), 22.09 * 1.02)                                    # the largest peak, not the model
    bd = bdir("p2", "413x413", {11: 99.0}, rule="an older rule")
    assert close(build.need_gib(bd, "dsp"), 1.5e-4 * 413 * 413)                              # a record of another rule: no
    bd = bdir("p3", "413x413")
    (bd / "11").mkdir()
    (bd / "11" / "vtr.json").write_text(json.dumps(dict(rule=status.RULE, flow=dict(vpr_gib=None))))
    assert close(build.need_gib(bd, "dsp"), 1.5e-4 * 413 * 413)                              # a seed with no peak


def t_reserved_counts_what_the_running_builds_still_take():
    me, a, b, c, d = (bdir(n, dev) for n, dev in (("me", "100x100"), ("a", "500x500"), ("b", "500x500"),
                                                   ("c", "500x500"), ("d", None)))
    need = 1.5e-4 * 500 * 500                                                                # 37.5 GiB
    builds = [("dsp", x) for x in (me, a, b, c, d)]
    rss = {a / "11": 30.0, b / "13": 50.0}                                    # a: 7.5 GiB to come; b: above its peak
    lk = lambda bd: bd in (me, a, b, c, d)                                    # noqa: E731
    assert close(build.reserved_gib(builds, me, time.time(), rss, lk), (need - 30.0) + 0.0 + need)   # c: between seeds
    assert close(build.reserved_gib(builds, me, time.time(), rss, lambda bd: bd == a), need - 30.0)  # no lock: 0
    assert close(build.reserved_gib(builds, a, time.time(), rss, lambda bd: bd == a), 0.0)           # itself: 0
    assert close(build.reserved_gib([], me, time.time(), {}, lk), 0.0)


def t_first_come_first_served():
    me, early, late = bdir("f_me", "100x100"), bdir("f_early", "500x500"), bdir("f_late", "500x500")
    need = 1.5e-4 * 500 * 500
    (early / "waiting").write_text("100.0\n")
    (late / "waiting").write_text("300.0\n")
    builds = [("dsp", x) for x in (me, early, late)]
    lk = lambda bd: True                                                      # noqa: E731
    assert close(build.reserved_gib(builds, me, 200.0, {}, lk), need)         # the early one counts, the late one not
    assert close(build.reserved_gib(builds, me, 50.0, {}, lk), 0.0)           # I came first: no one counts
    assert close(build.reserved_gib(builds, me, 100.0, {}, lk), 0.0)          # the same time: not before me


def t_gate_waits_then_starts():
    me, big = bdir("g_me", "200x200"), bdir("g_big", "500x500")              # me 6 GiB, big 37.5 GiB
    lines, frees = [], iter([40.0, 50.0, 60.0])
    rss = iter([{big / "11": 10.0}, {big / "11": 30.0}, {}])                  # big: 27.5, 7.5, then its build ends
    lk = lambda bd: bd == big and not ended[0]                                # noqa: E731
    ended = [False]

    def free():
        v = next(frees)
        ended[0] = v == 60.0
        return v

    w = build.wait_for_memory("dsp", me, TMP, lines.append, builds=[("dsp", me), ("dsp", big)], free=free,
                              rss=lambda: next(rss), is_locked=lk, nap=0)
    # 40 - 27.5 = 12.5 < 16; 50 - 7.5 = 42.5 >= 16: the seed starts at the second check
    assert w >= 0 and not (me / "waiting").exists(), lines
    assert len(lines) == 2 and "it waits" in lines[0] and "the seed starts" in lines[1], lines


def t_gate_with_room_says_nothing():
    me = bdir("q_me", "200x200")
    lines = []
    build.wait_for_memory("dsp", me, TMP, lines.append, builds=[("dsp", me)], free=lambda: 16.0, rss=dict,
                          is_locked=lambda bd: False, nap=0)
    assert lines == [] and not (me / "waiting").exists()                      # 16 >= 6 + 10 exactly: it starts


def t_gate_with_no_device_does_not_wait():
    me = bdir("z_me")
    assert build.wait_for_memory("dsp", me, TMP, print, builds=[], free=lambda: 0.0, rss=dict, nap=0) == 0.0


def t_waiting_file_keeps_its_first_time():
    me, other = bdir("k_me", "200x200"), bdir("k_other", "500x500")
    frees, seen = iter([0.0, 0.0, 100.0]), []

    def free():
        if (me / "waiting").exists():
            seen.append(build.waits_since(me))
        return next(frees)

    build.wait_for_memory("dsp", me, TMP, lambda m: None, builds=[("dsp", me), ("dsp", other)], free=free,
                          rss=dict, is_locked=lambda bd: bd == other, nap=0)
    assert len(seen) == 2 and seen[0] == seen[1], seen                       # one arrival time over the whole wait



def sized(name: str, avail: list, used: int = 426, area: float = 6923.0):
    """sizing() on a fake pack: try k packs on a grid with avail[k] blocks of the busiest type (the last value repeats)."""
    calls, said = [], []

    def pack(blif, arch, wd, target):
        k = min(len(calls), len(avail) - 1)
        calls.append(target)
        side = 168 + k
        return 0, dict(device=f"{side}x{side}", util=area / side / side, busiest="dsp_top", busiest_util=used / avail[k])

    old, build.pack = build.pack, pack
    try:
        out = build.sizing(dict(arch="a.xml"), bdir(name), dict(top="k"), dict(blif="b.blif"), said.append)
    finally:
        build.pack = old
    return out, calls, said


def t_sizing_tries_8_targets():
    # the regression of 2026-11-25 (Hybrid 128x64, full precision): 426 of 473 DSPs = 90.06 % on tries 2 to 6, 484 at try 7
    out, calls, said = sized("s1", [451, 462, 473, 473, 473, 473, 473, 484])
    assert out and len(calls) == 8 and len(out["tries"]) == 7 and out["sized"]["busiest_util"] == 426 / 484, (out, calls)
    assert out["sized"]["device"] == "175x175" and out["rule"] == status.RULE and "FAIL" not in "".join(said)
    assert json.loads((TMP / "s1" / "size" / "size.json").read_text()) == out
    assert calls[0] is None and all(a > b for a, b in zip(calls[1:], calls[2:])), calls       # each target is below the last
    out, calls, said = sized("s2", [451, 473])                                               # never at 90 %: 8 tries, no record
    assert out is None and len(calls) == 9 and "sizing: FAIL" in said[-1] and not (TMP / "s2" / "size" / "size.json").exists()
    out, calls, said = sized("s3", [474])                                                    # 426 / 474 = 89.9 %: the auto size
    assert out and len(calls) == 1 and out["target"] is None and out["vpr_args"] == [] and out["tries"] == []
    out, calls, said = sized("s4", [473, 474])                                               # the first try is enough
    assert out and len(calls) == 2 and out["vpr_args"] == ["--target_utilization", f"{calls[1]:.5f}"]
    assert abs(calls[1] - 6923.0 / 168 / 168 * 0.9 / (426 / 473)) < 1e-12                    # U x 0.9 / M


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
