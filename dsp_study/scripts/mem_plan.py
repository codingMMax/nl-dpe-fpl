#!/usr/bin/env python3
"""mem_plan.py — the memory of a set of builds against the time, from the logs of builds that are at an end.
A build has a synthesis part (elaboration, Parmys, ABC: a small memory) and a VPR part. The VPR log gives the
time of each stage and the highest memory up to that stage (max_rss). The profile of a build class is: HEAD and then
SYN GiB from its start to the start of VPR, then the max_rss steps of the VPR stages (a stage counts with its end value from its
start: the profile is never below the real memory).
A schedule is a list of (name, class, start in hours from now). The script prints the sum of the profiles against the
time, its peak, and the builds at the peak.

  mem_plan.py profiles                 the profile of each class
  mem_plan.py plan <file.json>         the memory of a schedule: [{"name": ..., "cls": ..., "start": hours}, ...]
  mem_plan.py selftest                 the function mem() at its limits
  mem_plan.py seed11 <HH:MM>           the new seed-11 builds (launch_seed11_new.sh) with a launch at that time today:
                                       the peak for each value of its two switches
"""
import json
import re
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "work" / "runs"
HEAD = (0.2, 3.6)  # the first 0.2 h of a build (elaboration, Parmys): 3.6 GiB at the most ("MEM: ... peak" of the Yosys
                   # logs: 0.6 to 1.6 GiB in the elaboration, 1.3 to 3.6 GiB in Parmys)
SYN = 2.0          # GiB of one build in ABC, the long part before VPR (measured with ps on 2026-11-16, 3.8 h into ABC:
                   # 1.7 GiB for DSP-only d_model 768, 1.0 GiB for DPE-based 512x128)
# class -> the reference build (a build that is at an end) and its VTR run folder
REF = {
    "dsp128": ("dsp/128x64/attention_o_bert_tiny/ext0_original_seed13", "s13"),
    "dsp192": ("dsp/128x64/attention_o_128x192x64/ext0_original_seed13", "s13"),
    "dsp768": ("dsp/128x64/attention_o_bert_base/ext0_original_seed11", "s11"),
    "dpe128x64_128": ("dpe/128x64/attention_o_bert_tiny/ext0_seed13", "s13"),
    "dpe128x64_192": ("dpe/128x64/attention_o_128x192x64/ext0_seed13", "s13"),
    "dpe128x64_768": ("dpe/128x64/attention_o_bert_base/ext0_seed13", "s13"),
    "dpe512x128_128": ("dpe/512x128/attention_o_bert_tiny/ext0_seed11", "s11"),
    "dpe512x128_192": ("dpe/512x128/attention_o_128x192x64/ext0_seed11", "s11"),
    "dpe512x128_768": ("dpe/512x128/attention_o_bert_base/ext0_seed11", "s11"),
}
STAGE = re.compile(r"^# (.+?) took ([0-9.]+) seconds \(max_rss ([0-9.]+) MiB")


PROFILES = Path(__file__).resolve().parent / "mem_profiles.json"   # the profiles, saved before the old builds went out


def profile(cls: str) -> dict:
    """The profile of one class: total hours, the hour at which VPR starts, and the steps (hour from the start of the
    build, GiB) of the VPR part. From mem_profiles.json when it has the class (the builds of the logs are gone)."""
    if PROFILES.is_file():
        saved = json.loads(PROFILES.read_text())
        if cls in saved:
            return dict(saved[cls], steps=[tuple(s) for s in saved[cls]["steps"]])
    rel, sub = REF[cls]
    b = RUNS / rel
    run = b / sub
    t0 = (b / "elab.ys").stat().st_mtime                       # the first file of the build
    pre = next(run.glob("*.pre-vpr.blif")).stat().st_mtime     # the end of the synthesis part
    end = (run / "vpr.out").stat().st_mtime
    steps, t, text = [], pre, (run / "vpr.out").read_text(errors="replace")
    for line in text.splitlines():
        m = STAGE.match(line)
        if m:
            steps.append(((t - t0) / 3600, float(m.group(3)) / 1024, m.group(1)))   # the stage starts at t
            t += float(m.group(2))
    top = max(float(x) for x in re.findall(r"max_rss ([0-9.]+) MiB", text)) / 1024  # also the stages below the top level
    if top > steps[-1][1]:
        steps.append((steps[-1][0], top, "highest value of the log"))
    return dict(cls=cls, total=(end - t0) / 3600, vpr=(pre - t0) / 3600, steps=steps,
                peak=max(g for _, g, _ in steps))


def mem(p: dict, h: float) -> float:
    """The memory of one build, h hours after its start."""
    if h < 0 or h > p["total"]:
        return 0.0
    if h < p["vpr"]:
        return HEAD[1] if h < HEAD[0] else SYN
    g = SYN
    for t, gib, _ in p["steps"]:
        if h >= t:
            g = max(g, gib)
    return g


T13 = 17 + 34.75 / 60          # the start of the 4 builds of seed 13 that run (2026-11-16 17:34:45), in hours of the day
D = ("128", "192", "768")


def seed11(launch: float, small: str, big: str, profs: dict) -> list:
    """The schedule, in hours after the launch: the 4 builds of seed 13 that run, the 4 builds of seed 17 (each chain
    of launch_dsp_dpe_seeds.sh starts them when its builds of seed 13 end), and the 9 new builds of seed 11.
    small: the DSP-only builds at d_model 128 and 192 start now, or after the DSP-only d_model 768 build of seed 13.
    big: the DSP-only d_model 768 build starts now, or after the one of seed 17."""
    r = T13 - launch
    end13 = r + profs["dsp768"]["total"]
    end13l = r + max(profs[f"dpe512x128_{d}"]["total"] for d in D)
    out = [dict(name="dsp768 s13", cls="dsp768", start=r), dict(name="dsp768 s17", cls="dsp768", start=end13)]
    out += [dict(name=f"dpe512 {d} s13", cls=f"dpe512x128_{d}", start=r) for d in D]
    out += [dict(name=f"dpe512 {d} s17", cls=f"dpe512x128_{d}", start=end13l) for d in D]
    t = 0.0 if small == "now" else max(0.0, end13)
    out += [dict(name="dsp128 s11", cls="dsp128", start=t), dict(name="dsp192 s11", cls="dsp192", start=t)]
    out.append(dict(name="dsp768 s11", cls="dsp768", start=0.0 if big == "now" else end13 + profs["dsp768"]["total"]))
    out += [dict(name=f"dpe128 {d} s11", cls=f"dpe128x64_{d}", start=0.0) for d in D]
    out += [dict(name=f"dpe512 {d} s11", cls=f"dpe512x128_{d}", start=0.0) for d in D]
    return out


def curve(sched: list, profs: dict) -> list:
    """(hour, GiB) for each minute of the schedule."""
    horizon = max(s["start"] + profs[s["cls"]]["total"] for s in sched)
    return [(k / 60, sum(mem(profs[s["cls"]], k / 60 - s["start"]) for s in sched)) for k in range(int(horizon * 60) + 2)]


def clock(launch: float, h: float) -> str:
    m = round((launch + h) * 60)
    return f"{m // 60 % 24:02d}:{m % 60:02d}" + (" (+1 day)" if m >= 24 * 60 else "")


def main(argv) -> int:
    profs = {c: profile(c) for c in REF}
    if argv[:1] == ["seed11"]:
        hh, mm = (int(x) for x in argv[1].split(":"))
        launch = hh + mm / 60
        hi = profs["dsp768"]["steps"]
        rise = next(t for t, g, _ in hi if g >= 0.5 * profs["dsp768"]["peak"])    # the start of the high part
        for small in ("now", "after"):
            for big in ("now", "after"):
                sch = seed11(launch, small, big, profs)
                c = curve(sch, profs)
                h, g = max(c, key=lambda x: x[1])
                win = sorted((s["start"] + rise, s["start"] + profs["dsp768"]["total"]) for s in sch if s["cls"] == "dsp768")
                gaps = [b[0] - a[1] for a, b in zip(win, win[1:])]
                end = max(s["start"] + profs[s["cls"]]["total"] for s in sch)
                print(f"small {small:5} big {big:5}: peak {g:6.1f} GiB at {clock(launch, h)}; above 100 GiB for "
                      f"{sum(1 for _, x in c if x > 100)} min; end {clock(launch, end)}; time between two high parts "
                      f"of DSP-only d_model 768: {', '.join(f'{x:.2f} h' for x in gaps)}")
        return 0
    if argv[:1] == ["profiles"]:
        for c, p in profs.items():
            big = [(t, g, n) for t, g, n in p["steps"] if g >= 0.5 * p["peak"]]
            print(f"{c:15} total {p['total']:.2f} h, VPR from {p['vpr']:.2f} h, peak {p['peak']:.1f} GiB; "
                  f"at half of the peak or more from {big[0][0]:.2f} h ({big[0][2]})")
        return 0
    if argv[:1] == ["selftest"]:
        return selftest()
    if argv[:1] == ["plan"]:
        sched = json.loads(Path(argv[1]).read_text())
        ends = [s["start"] + profs[s["cls"]]["total"] for s in sched]
        horizon, step, rows = max(ends), 1 / 60, []
        k = 0
        while k * step <= horizon:
            h = k * step
            parts = [(mem(profs[s["cls"]], h - s["start"]), s["name"]) for s in sched]
            rows.append((h, sum(g for g, _ in parts), parts))
            k += 1
        peak = max(rows, key=lambda r: r[1])
        print(f"{len(sched)} builds; the last one ends at {horizon:.2f} h; peak {peak[1]:.1f} GiB at {peak[0]:.2f} h")
        print("at the peak: " + ", ".join(f"{n} {g:.1f}" for g, n in sorted(peak[2], reverse=True) if g > SYN))
        for lim in (90, 100, 110):
            over = [h for h, g, _ in rows if g > lim]
            print(f"above {lim} GiB: {len(over)} min" + (f" ({over[0]:.2f} h to {over[-1]:.2f} h)" if over else ""))
        print("each half hour (h: GiB): " + "  ".join(f"{h:.1f}: {g:.0f}" for h, g, _ in rows[::30]))
        for s, e in sorted(zip(sched, ends), key=lambda x: x[1]):
            print(f"  {s['name']:28} start {s['start']:6.2f} h, end {e:6.2f} h")
        return 0
    print(__doc__)
    return 2


def selftest() -> int:
    """mem() of a made profile: 5 h in total, VPR from 3 h, steps of 6 GiB at 3 h and 40 GiB at 4 h."""
    p = dict(total=5.0, vpr=3.0, steps=[(3.0, 6.0, "a"), (4.0, 40.0, "b"), (4.5, 40.0, "c")], peak=40.0)
    assert mem(p, -0.01) == 0.0 and mem(p, 5.01) == 0.0                  # before the start, after the end
    assert mem(p, 0.0) == HEAD[1] and mem(p, HEAD[0] - 1e-9) == HEAD[1]   # the first part of the synthesis
    assert mem(p, HEAD[0]) == SYN and mem(p, 2.999) == SYN                # ABC, up to the start of VPR
    assert mem(p, 3.0) == 6.0 and mem(p, 3.999) == 6.0 and mem(p, 4.0) == 40.0 and mem(p, 5.0) == 40.0
    q = dict(total=5.0, vpr=3.0, steps=[(3.0, 1.0, "small")], peak=1.0)   # a VPR stage below SYN: never below SYN
    assert mem(q, 3.5) == SYN
    r = dict(total=0.1, vpr=0.05, steps=[(0.05, 9.0, "x")], peak=9.0)     # VPR starts in the first part
    assert mem(r, 0.04) == HEAD[1] and mem(r, 0.05) == 9.0
    for c in REF:                                                         # the real profiles: steps in order, never down
        s = profile(c)["steps"]
        assert s and all(a[0] <= b[0] and a[1] <= b[1] for a, b in zip(s, s[1:])), c
    print("selftest ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
