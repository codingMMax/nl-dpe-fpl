#!/usr/bin/env python3
"""build.py — the driver of the VTR builds (exp.md section 4, D20, D22).
A build is one point: <d_model>_<RxC> (Hybrid, DPE-based) or <d_model> (DSP-only), at n = 2048. The builds run in
parallel, each in its own process. One build does its seeds in order, 11 -> 13 -> 17, with no command between them.
Before its VPR run, each seed looks for the synthesis cache of its build. With no cache of the build's key, the seed
first runs the synthesis (elaboration, Parmys, ABC) and writes the cache; then each seed runs VPR only on the cache.
Before each VPR run, the memory gate (exp.md D26) waits until the predicted peak of the seed fits in the free memory.
Folders (status.py: build_dir, seed_dir), under work/vtr_run:
  <impl>/<d_model>/<RxC>/       one build of the Hybrid (hybrid) or DPE-based (dpe) head; DSP-only: dsp/<d_model>/
    gen/                         the generated top
    elab/                        the Yosys elaboration of the top (the top name and the crossbar count)
    synth/                       the synthesis run: vtr.json (its record), flow.log and the VTR files
    cache/                       <stem>.blif (the netlist after ABC) and key.json (its key and its synthesis gates)
    <seed>/                      the VPR run of one seed: vtr.json (the record), flow.log and the VTR files
    build.log, lock              the log of the build; the lock of the process that builds it
The key: the checksum of the top (no comments, no blank lines) and of the arch file.
Resume: start the same command again. A unit (the synthesis, a seed) with a record is not built again. A unit folder
with no record is a run that did not end: the driver renames it to <name>.killed-<time> and runs the unit again. A
flow that a signal ended (the server killed it) gets no record, and its build stops: nothing runs again by itself. A
flow that failed for another reason has a record and stays failed. A second process for a build that runs stops.

  build.py list [--impl hybrid,dpe] [--dm 128,768] [--xbar 128x64]     the builds of the plan and their folders
  build.py run IMPL DM [XBAR] [--dry]                                     one build, its seeds in order
  build.py launch [--impl ...] [--dm ...] [--xbar ...] [--jobs N] [--dry]  the builds in parallel, the largest first
  build.py queue [--jobs N] [--min-free GiB] [--show]                     the queue of the plan: the record of each
                                                                          build (queue.txt) and a launch when a build ends
  build.py mem                                                            the memory of the builds that run now
  build.py smoke                                                          a small circuit through the same steps
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent             # dsp_study/scripts/
STUDY = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(STUDY))
sys.path.insert(0, str(HERE))
import run  # noqa: E402  (mapping, gen, arch, vtr)
import status  # noqa: E402  (the plan and the folders)

smoke = run.vtr.smoke                              # dse/vtr/smoke.py: the VTR command, the logs
N = status.BUILD_NS[0]
SMOKE_ROOT = STUDY / "work" / "tmp" / "vtr_run_smoke"
SMOKE_V = """// smoke_top: a small circuit for the smoke test of build.py: registers and an accumulator, no DSP, no crossbar.
module smoke_top (input wire clk, input wire [7:0] a, input wire [7:0] b, output reg [15:0] y);
    reg [7:0] ra, rb;
    always @(posedge clk) begin
        ra <= a;
        rb <= b;
        y <= y + {8'd0, ra ^ rb};
    end
endmodule
"""


def checksum(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def write(path: Path, text: str) -> None:
    """The file in one step: a kill leaves the old file or the new file, not a part."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def plan_builds(impl=None, dms=None, xbars=None) -> list:
    """(variant, size, d_model) of each build of the plan, the largest first: DPE-based, then DSP-only, then Hybrid,
    each from the largest crossbar and d_model."""
    out = [(v, s, dm) for v, s in status.plan() for dm in status.planned(v, s)
           if (not impl or v in impl) and (not dms or dm in dms) and (v == "dsp" or not xbars or s in xbars)]
    area = lambda s: int(s.split("x")[0]) * int(s.split("x")[1])      # noqa: E731
    return sorted(out, key=lambda b: (("dpe", "dsp", "hybrid").index(b[0]), -area(b[1]), -b[2]))


def label(variant: str, size: str, dm: int) -> str:
    return f"{variant} {dm}" if variant == "dsp" else f"{variant} {dm}_{size}"


def source(variant: str, size: str, dm: int, gen_dir: Path) -> dict:
    """The top of one build, written to gen_dir: path, top, expected counts and arch; or the reason of a stop."""
    R, C = (int(x) for x in size.split("x"))
    blk = run.mapping.resolve("attention_o", status.shape_name(N, dm, status.D), R, C)
    v = blk["variants"][variant]
    if v["status"] != "ready":
        return dict(stop=str(v["status"]))
    keep, run.gen.GEN = run.gen.GEN, gen_dir
    try:
        e = run.gen.emit(variant, blk["block"], blk["size"], blk["point"], R, C, v["params"])
    finally:
        run.gen.GEN = keep
    arch = run.arch.original() if variant == "dsp" else run.arch.both(R, C)
    return dict(path=Path(e["path"]).resolve(), top=e["top"], expected=v["expected"], arch=Path(arch).resolve())


def vtr_flow(design: Path, arch: Path, wd: Path, seed: int | None, stage: str, vpr_args=()) -> dict:
    """One run of run_vtr_flow.py in the folder wd. stage "synth": Parmys and ABC (-ending_stage abc); "vpr": VPR only
    on a netlist (-starting_stage vpr) with the VPR options of the head (vpr_args: the DSP-only head has the target
    utilization of exp.md D15). killed: a signal ended the flow or the tool that it ran."""
    py = smoke.VTR_ROOT / ".venv" / "bin" / "python"
    cmd = smoke.build_vtr_command(smoke.VTR_ROOT / "vtr_flow" / "scripts" / "run_vtr_flow.py", py if py.is_file() else None,
                                  design, arch, smoke.ROUTE_CHAN_WIDTH, smoke.SDC, wd, seed=seed)
    cmd += ["-ending_stage", "abc"] if stage == "synth" else ["-starting_stage", "vpr", *vpr_args]
    t0 = time.time()
    with open(wd / "flow.log", "w") as fh:
        rc = subprocess.run(cmd, cwd=wd, stdout=fh, stderr=subprocess.STDOUT).returncode
    out = dict(rc=rc, wall_s=round(time.time() - t0, 1), stage=stage, killed=killed(wd, rc),
               peak_gib=round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20, 2))   # the largest tool so far
    log = smoke.find_vpr_log(wd)
    if stage == "vpr" and log.exists():
        try:
            out["wirelength"], out["fmax_mhz"] = smoke.parse_metrics(log)
        except (ValueError, FileNotFoundError) as e:
            out["metric_error"] = str(e)
        out["resources"] = smoke.parse_resources(log)
        rss = [float(x) for x in re.findall(r"max_rss ([0-9.]+) MiB", log.read_text(errors="replace"))]
        out["vpr_gib"] = round(max(rss) / 1024, 2) if rss else None
    return out


def killed(wd: Path, rc: int) -> bool:
    """True when a signal ended the flow: the flow script itself (rc < 0), or the tool that it ran. run_vtr_flow.py
    gives the return code of the tool ("returncode : N" in flow.log, "exited with return code N" in output.txt): a
    signal is N < 0, or N = 128 + the signal when the tool runs under `time` (VPR: 137 for a kill by the server, 143
    for a stop). VPR's own codes are 1 and 2."""
    text = "".join((wd / n).read_text(errors="replace") for n in ("flow.log", "output.txt") if (wd / n).is_file())
    codes = [int(x) for x in re.findall(r"return ?code\s*:?\s*(-?\d+)", text)]
    return rc < 0 or any(c < 0 or c > 128 for c in codes)


def fresh(wd: Path, say) -> None:
    """A unit folder for a new run. A folder that is there has no record: its run did not end. It keeps its files under
    a new name."""
    if wd.exists():
        old = wd.with_name(f"{wd.name}.killed-{time.strftime('%Y%m%d-%H%M%S')}")
        wd.rename(old)
        say(f"  {wd.name}: a run that did not end; its folder is now {old.name}")
    wd.mkdir(parents=True)


def synthesize(s: dict, bd: Path, key: dict, say) -> dict | None:
    """The synthesis of one build: the elaboration, Parmys and ABC, then the cache. Returns the cache; None when the
    synthesis has a record of a failure, fails now, or a signal ends it."""
    wd = bd / "synth"
    if (wd / "vtr.json").exists():
        old = json.loads((wd / "vtr.json").read_text())
        if old.get("key") == key and not old.get("ok"):    # a synthesis of this key that failed: no second run by itself
            say(f"  synthesis: has a record of a failure ({old.get('error')}), no build")
            return None
        wd.rename(wd.with_name(f"synth.older-{time.strftime('%Y%m%d-%H%M%S')}"))   # an older text, or its cache is gone
        wd.mkdir()
    else:
        fresh(wd, say)
    t0 = time.time()
    e = run.vtr.elab(s["path"], s["top"], s["arch"], bd / "elab", s["expected"])
    rec = dict(ok=False, key=key, elab=e)
    if e.get("rc", 0) < 0:                          # a signal ended Yosys
        say("  synthesis: a signal ended the elaboration (the server killed it?). No record: start the build again to resume")
        return None
    if e["ok"]:
        f = vtr_flow(s["path"], s["arch"], wd, None, "synth")
        net = wd / f"{s['path'].stem}.abc.blif"
        rec.update(flow=f)
        if f["killed"]:
            say(f"  synthesis: a signal ended it after {f['wall_s'] / 60:.1f} min (the server killed it?). No record: "
                "start the build again to resume")
            return None
        rec["ok"] = f["rc"] == 0 and net.is_file()
    rec["error"] = None if rec["ok"] else (e.get("error") or f"the synthesis failed (rc {rec['flow']['rc']}, {wd / 'flow.log'})")
    rec["wall_s"] = round(time.time() - t0, 1)
    if rec["ok"]:
        gates = run.vtr.gates(wd)
        (bd / "cache").mkdir(exist_ok=True)
        blif = bd / "cache" / f"{s['path'].stem}.blif"
        shutil.copy2(net, blif.with_name(blif.name + ".tmp"))
        os.replace(blif.with_name(blif.name + ".tmp"), blif)
        syn = {k: gates[k] for k in ("blif", "dpe_cells", "dsp_cells", "ram_atoms", "latches", "always_active_srst",
                                     "setting_constant") if k in gates}
        write(bd / "cache" / "key.json", json.dumps(dict(key=key, blif=blif.name, gates=syn), indent=1) + "\n")   # the last step
    write(wd / "vtr.json", json.dumps(rec, indent=1, default=str) + "\n")
    say(f"  synthesis: {'ok, the cache is ' + str(bd / 'cache') if rec['ok'] else 'FAIL ' + str(rec['error'])}, "
        f"{rec['wall_s'] / 60:.1f} min, peak {(rec.get('flow') or {}).get('peak_gib')} GiB")
    return status.cache_of(bd, key) if rec["ok"] else None


def block_area(arch: Path) -> dict:
    """The grid tiles of one block of each type, as VPR counts them in its device utilization (tile width x height /
    capacity): clb 1, dsp_top 4, memory 2, wc the cells of the crossbar tile (the tile metric), io 1/8 (8 pads a tile)."""
    text = Path(arch).read_text(errors="replace")
    m = re.search(r'<sub_tile name="io" capacity="(\d+)"', text)
    return dict(clb=1, dsp_top=4, memory=2, wc=run.vtr.xbar_cells(arch), io=1 / int(m.group(1) if m else 8))


def usage(log: Path, arch: Path) -> dict | None:
    """The device of a VPR log: the grid (W, H), the used and available blocks of each type ("Resource usage"), the
    busiest type, and the device utilization as VPR computes it (the area of the used blocks / W H)."""
    text = Path(log).read_text(errors="replace")
    g = re.search(r"FPGA sized to (\d+) x (\d+)", text)
    if not g or "Resource usage..." not in text:
        return None
    blk = text[text.rindex("Resource usage..."):]
    used = {t: int(n) for n, t in re.findall(r"Netlist\s+(\d+)\s+blocks of type: (\w+)", blk)}
    avail = {t: int(n) for n, t in re.findall(r"Architecture\s+(\d+)\s+blocks of type: (\w+)", blk)}
    area = block_area(arch)
    types = {t: (used[t], avail[t], used[t] / avail[t]) for t in used if avail.get(t)}
    top = max(types, key=lambda t: types[t][2])
    W, H = int(g.group(1)), int(g.group(2))
    a_used = sum(n * area.get(t, 1) for t, n in used.items())
    return dict(device=f"{W}x{H}", grid=W * H, util=a_used / (W * H), busiest=top, busiest_util=types[top][2],
                types={t: dict(used=u, avail=a) for t, (u, a, _) in types.items()})


def pack(blif: Path, arch: Path, wd: Path, target: float | None) -> tuple:
    """VPR packing alone on a netlist, at VPR's auto size or at a target utilization: (exit code, usage). The packing
    does not use the seed, and with no channel width VPR builds no routing graph."""
    wd.mkdir(parents=True, exist_ok=True)
    cmd = [str(smoke.VTR_ROOT / "vpr" / "vpr"), str(arch), blif.stem, "--circuit_file", str(blif), "--sdc_file",
           str(smoke.SDC), "--pack"] + (["--target_utilization", f"{target:.5f}"] if target else [])
    with open(wd / "vpr_pack.log", "w") as fh:
        rc = subprocess.run(cmd, cwd=wd, stdout=fh, stderr=subprocess.STDOUT).returncode
    return rc, (usage(wd / "vpr_pack.log", arch) if rc == 0 else None)


def sizing(s: dict, bd: Path, key: dict, cache: dict, say) -> dict | None:
    """The target utilization of one build (exp.md D15): the busiest block type at most HEADROOM used. A packing at
    VPR's auto size gives the busiest type's use M and the device utilization U; the target is U x HEADROOM / M (the
    grid grows by M / HEADROOM). A packing at that target checks it; a type above HEADROOM lowers the target and packs
    again (8 times at the most: the DSP count of a grid grows in steps). M at or below HEADROOM at auto size: the auto
    size. Writes size/size.json."""
    sz = bd / "size"
    f = sz / "size.json"
    if f.is_file():
        old = json.loads(f.read_text())
        if old.get("key") == key and old.get("rule") == status.RULE:
            return old
        sz.rename(sz.with_name(f"size.older-{time.strftime('%Y%m%d-%H%M%S')}"))
    else:
        fresh(sz, say)
    t0 = time.time()
    rc, auto = pack(cache["blif"], s["arch"], sz / "auto", None)
    tries, target, at = [], None, auto
    if auto and auto["busiest_util"] > status.HEADROOM:
        target = auto["util"] * status.HEADROOM / auto["busiest_util"]
        for k in range(8):
            rc, at = pack(cache["blif"], s["arch"], sz / f"try{k + 1}", target)
            tries.append(dict(target=round(target, 5), device=(at or {}).get("device"), busiest=(at or {}).get("busiest"),
                              busiest_util=(at or {}).get("busiest_util")))
            if not at or at["busiest_util"] <= status.HEADROOM:
                break
            target *= status.HEADROOM / at["busiest_util"] * 0.995
    if rc < 0 or rc > 128:
        say(f"  sizing: a signal ended VPR (the server killed it?). No record: start the build again to resume")
        return None
    if not at or at["busiest_util"] > status.HEADROOM:
        say(f"  sizing: FAIL (VPR exit {rc}, {sz})")
        return None
    out = dict(key=key, rule=status.RULE, target=round(target, 5) if target else None,
               vpr_args=["--target_utilization", f"{target:.5f}"] if target else [],
               auto=dict((k, auto[k]) for k in ("device", "util", "busiest", "busiest_util")),
               sized=dict((k, at[k]) for k in ("device", "util", "busiest", "busiest_util")), tries=tries,
               wall_s=round(time.time() - t0, 1))
    write(f, json.dumps(out, indent=1) + "\n")
    say(f"  sizing: auto {auto['device']} ({auto['busiest']} {auto['busiest_util']:.3f} used) -> "
        f"{'target ' + format(target, '.5f') if target else 'the auto size'}: {at['device']}, {at['busiest']} "
        f"{at['busiest_util']:.3f} used, device utilization {at['util']:.3f}, {out['wall_s'] / 60:.1f} min")
    return out


def record(flow: dict, gates: dict, expected: dict, arch: Path) -> dict:
    """The checks and the tiles of one seed (the rules of vtr.build)."""
    res = flow.get("resources") or {}
    checks = dict(flow=flow["rc"] == 0 and bool(flow.get("fmax_mhz")),
                  crossbars=res.get("wc", 0) == expected["dpe"] and gates.get("dpe_cells") == expected["dpe"],
                  dsps=res.get("dsp_top", 0) == expected["dsp"] and gates.get("dsp_cells") == expected["dsp"],
                  no_folded_reset=gates.get("always_active_srst") == 0)
    out = dict(flow=flow, gates=gates, checks=checks, ok=all(checks.values()))
    if res:
        out["tiles"] = (res.get("clb", 0) + run.vtr.xbar_cells(arch) * res.get("wc", 0) + 4 * res.get("dsp_top", 0)
                        + 2 * res.get("memory", 0))
    return out


def run_build(variant: str, size: str, dm: int, root: Path, seeds=status.SEEDS, dry=False, src: dict | None = None) -> int:
    """One build: the top, then each seed in order (the synthesis before the first seed with no cache). src: a given
    top (the smoke test); default the plan's top. Exit 0: each seed has a valid record; 1: a failure; 2: the build
    runs in another process; 3: a signal ended a flow."""
    bd = status.build_dir(variant, size, dm, root)
    bd.mkdir(parents=True, exist_ok=True)
    lock = open(bd / "lock", "a")
    if not dry:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"{label(variant, size, dm)}: another process builds it now ({bd / 'lock'}): no second build")
            return 2
        (bd / "waiting").unlink(missing_ok=True)       # a mark of a process that ended at the gate
    logf = open(bd / "build.log", "a")

    def say(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    s = src or source(variant, size, dm, bd / "gen")
    if "stop" in s:
        say(f"{label(variant, size, dm)}: the mapping stops the build: {s['stop']}")
        return 1
    key = dict(top=status.key_text(s["path"]), arch=checksum(s["arch"]))
    say(f"{label(variant, size, dm)}: top {s['top']}, source {s['path']}, arch {s['arch'].name}, expected {s['expected']}")
    fails = 0
    cache = status.cache_of(bd, key)
    for seed in seeds:
        sd = status.seed_dir(variant, size, dm, seed, root)
        if (sd / "vtr.json").exists():
            old = json.loads((sd / "vtr.json").read_text())
            if old.get("key") == key and old.get("rule") == status.RULE:
                say(f"  seed {seed}: has a record, no build")
                continue
            if not dry:                            # a record of an older text or of another sizing rule: not this build
                name = f"{seed}.older-{time.strftime('%Y%m%d-%H%M%S')}"
                sd.rename(sd.with_name(name))
            say(f"  seed {seed}: its record is of an older text or of another sizing rule; its folder is now {seed}.older-<time>")
        if dry:
            say(f"  seed {seed}: {'VPR only, from the cache' if cache else 'the synthesis first (no cache of this key), then VPR'}")
            cache = cache or True
            continue
        cache = status.cache_of(bd, key) or synthesize(s, bd, key, say)       # each seed looks for the cache
        if not cache:
            return 1 if (bd / "synth" / "vtr.json").exists() else 3
        sz = sizing(s, bd, key, cache, say)                                    # the device of the rule (D15)
        if not sz:
            return 3
        wait_for_memory(variant, bd, root, say)                                # the memory gate (D26)
        say(f"  seed {seed}: VPR only, from the cache {cache['blif']}, {' '.join(sz['vpr_args']) or 'auto size'}")
        fresh(sd, say)
        f = vtr_flow(cache["blif"], s["arch"], sd, seed, "vpr", sz["vpr_args"])
        if f["killed"]:
            say(f"  seed {seed}: a signal ended it after {f['wall_s'] / 60:.1f} min (the server killed it?). No record: "
                "start the build again to resume. The build stops")
            return 3
        rec = record(f, dict(cache["gates"], device=run.vtr.gates(sd).get("device")), s["expected"], s["arch"])
        u = usage(smoke.find_vpr_log(sd), s["arch"]) if smoke.find_vpr_log(sd).exists() else None
        rec["device_use"] = u
        rec["checks"]["headroom"] = bool(u) and u["busiest_util"] <= status.HEADROOM
        rec["ok"] = all(rec["checks"].values())
        rec.update(seed=seed, top=s["top"], source=str(s["path"]), arch=str(s["arch"]), key=key, cache_used=True,
                   rule=status.RULE, vpr_args=sz["vpr_args"], expected=s["expected"], wall_s=f["wall_s"])
        write(sd / "vtr.json", json.dumps(rec, indent=1, default=str) + "\n")
        res = f.get("resources") or {}
        say(f"  seed {seed}: {'ok' if rec['ok'] else 'FAIL ' + str(rec['checks'])}, Fmax {f.get('fmax_mhz')} MHz, tiles "
            f"{rec.get('tiles')}, clb {res.get('clb')}, dpe {res.get('wc')}, dsp {res.get('dsp_top')}, mem "
            f"{res.get('memory')}, device {(u or {}).get('device')}, {(u or {}).get('busiest')} "
            f"{(u or {}).get('busiest_util', 0):.3f} used, {rec['wall_s'] / 60:.1f} min, VPR peak {f.get('vpr_gib')} GiB")
        fails += not rec["ok"]
    return 1 if fails else 0


def launch(builds: list, jobs: int, root: Path, dry: bool = False) -> int:
    """Each build in its own process and its own session (build.py run), at most `jobs` at one time, the largest
    first. A build that is at its end, or that another process builds, ends at once. dry: each process makes its top
    and prints its seeds, no VTR."""
    todo, alive = list(builds), []
    print(f"launch: {len(builds)} builds, at most {jobs} at one time, root {root}", flush=True)
    while todo or alive:
        alive = [p for p in alive if p.poll() is None]
        while todo and len(alive) < jobs:
            v, s, dm = todo.pop(0)
            bd = status.build_dir(v, s, dm, root)
            bd.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, str(Path(__file__).resolve()), "run", v, str(dm)] + ([] if v == "dsp" else [s]) \
                + ["--root", str(root)] + (["--dry"] if dry else [])
            p = subprocess.Popen(cmd, stdout=open(bd / "run.out", "a"), stderr=subprocess.STDOUT, start_new_session=True)
            print(f"  started {label(v, s, dm)}: pid {p.pid}", flush=True)
            alive.append(p)
        time.sleep(10)
    print("launch: each build is at its end", flush=True)
    return 0


STATES = ("finished", "running", "killed", "unlaunched", "failed", "stopped by the mapping")


def free_gib() -> float:
    info = dict(ln.split(":") for ln in Path("/proc/meminfo").read_text().splitlines())
    return int(info["MemAvailable"].split()[0]) / 2**20


def locked(bd: Path) -> bool:
    """True when a process holds the lock of the build (it builds it now)."""
    if not (bd / "lock").exists():
        return False
    with open(bd / "lock", "a") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fh, fcntl.LOCK_UN)
    return False


# exp.md D26, the memory gate before each VPR seed. VPR's peak grows with the device: about 1.3e-4 GiB for each grid cell
# (W H) for the DSP-only and Hybrid heads and 1.9e-4 for the DPE-based head (the seeds of 2026-11-18; DSP-only 768 at the
# auto size: 1.5e-4). The gate uses the upper values, and the margin covers the error and the other users.
GIB_PER_CELL = dict(dsp=1.5e-4, hybrid=1.5e-4, dpe=2.0e-4)
GATE_MARGIN_GIB = 10.0


def need_gib(bd: Path, variant: str) -> float | None:
    """The predicted VPR peak of one seed of the build in bd: the largest peak of its seeds with a record of the rule of
    today (x 1.02), else GIB_PER_CELL x W x H of its sized device (size/size.json). None: the build has no device yet."""
    peaks = []
    for seed in status.SEEDS:
        f = bd / str(seed) / "vtr.json"
        if f.is_file():
            rec = json.loads(f.read_text())
            if rec.get("rule") == status.RULE and (rec.get("flow") or {}).get("vpr_gib"):
                peaks.append(float(rec["flow"]["vpr_gib"]))
    if peaks:
        return max(peaks) * 1.02
    f = bd / "size" / "size.json"
    if not f.is_file():
        return None
    W, H = (int(x) for x in json.loads(f.read_text())["sized"]["device"].split("x"))
    return GIB_PER_CELL[variant] * W * H


def vpr_rss() -> dict:
    """The resident memory (GiB) of the VPR processes now, by the folder of each process."""
    out = {}
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if (p / "comm").read_text().strip() != "vpr":
                continue
            cwd = Path(os.readlink(p / "cwd"))
            kb = next(int(ln.split()[1]) for ln in (p / "status").read_text().splitlines() if ln.startswith("VmRSS:"))
        except (OSError, StopIteration, ValueError):
            continue
        out[cwd] = out.get(cwd, 0.0) + kb / 2**20
    return out


def waits_since(bd: Path) -> float | None:
    """The time at which the build in bd came to the gate (the file 'waiting'), or None."""
    try:
        return float((bd / "waiting").read_text().strip() or 0)
    except (OSError, ValueError):
        return None


def reserved_gib(builds: list, me: Path, since: float, rss: dict, is_locked=locked) -> float:
    """The memory that the other builds still take. A running build (a process holds its lock) with its device: its
    predicted peak less the memory of its VPR processes now (its full peak between two seeds). A build at the gate
    that came before `since`: its full peak (first come, first served). A build at the gate that came later: 0."""
    total = 0.0
    for v, bd in builds:
        if bd == me or not is_locked(bd):
            continue
        need = need_gib(bd, v)
        if need is None:
            continue
        t = waits_since(bd)
        if t is not None:
            total += need if t < since else 0.0
            continue
        now = sum(g for c, g in rss.items() if c == bd or bd in c.parents)
        total += max(0.0, need - now)
    return total


def wait_for_memory(variant: str, bd: Path, root: Path, say, builds=None, free=free_gib, rss=vpr_rss,
                    is_locked=locked, nap: float = 60) -> float:
    """exp.md D26: before a VPR seed, wait until the free memory less the memory that the other builds still take
    covers the predicted peak of this seed plus GATE_MARGIN_GIB. The build marks its wait (the file 'waiting', the time
    of its arrival). The check goes under one lock (root/gate.lock), so two builds at the gate do not take the same
    memory. Returns the minutes of the wait."""
    need = need_gib(bd, variant)
    if need is None:
        return 0.0
    if builds is None:
        builds = [(v, status.build_dir(v, s, dm, root)) for v, s, dm in plan_builds()]
    w, t0, told = bd / "waiting", time.time(), 0.0
    root.mkdir(parents=True, exist_ok=True)
    while True:
        with open(root / "gate.lock", "a") as g:
            fcntl.flock(g, fcntl.LOCK_EX)
            room = free() - reserved_gib(builds, bd, waits_since(bd) or t0, rss(), is_locked)
            if room >= need + GATE_MARGIN_GIB:
                w.unlink(missing_ok=True)
                if told:
                    say(f"  memory gate: room {room:.0f} GiB for a peak of {need:.0f} GiB: the seed starts after "
                        f"{(time.time() - t0) / 60:.0f} min")
                return (time.time() - t0) / 60
            if not w.exists():
                write(w, f"{t0}\n")
        if not told or time.time() - told > 1800:
            say(f"  memory gate: the seed needs {need:.0f} + {GATE_MARGIN_GIB:g} GiB, the room is {room:.0f} GiB: it waits")
            told = time.time()
        time.sleep(nap)


def state(v: str, s: str, dm: int, cur: dict, root: Path) -> tuple:
    """(state, note) of one build. finished: each seed has a valid record (or a failure that the plan accepts, D24) of
    the text and rule of today. running: a process holds its lock. failed: a synthesis, a sizing or a seed has a record
    of a failure (it waits for the user). killed: progress (a cache, a sizing, a seed record, a run that did not end)
    and no process. unlaunched: no progress."""
    bd = status.build_dir(v, s, dm, root)
    if cur["map"] != "ready":
        return "stopped by the mapping", status.reason(cur["map"])
    if locked(bd):
        return "running", ""
    p = status.point(v, s, dm, [], Path("/tmp"), n=N, cur=cur, runs=root)
    seeds = p["seeds"]
    if all(x["state"] in ("valid", "accepted") and x["text"] == "current" for x in seeds.values()):
        return "finished", ""
    bad = [str(k) for k, x in seeds.items() if x["state"] == "failed" and x["text"] == "current"]
    r = bd / "synth" / "vtr.json"
    if r.is_file() and not p["cache"]:
        rec = json.loads(r.read_text())
        if rec.get("key", {}).get("top") == cur["key"] and not rec.get("ok"):
            bad.append("synthesis")
    if bad:
        return "failed", "failed: " + ", ".join(bad)
    done = [str(k) for k, x in seeds.items() if x["state"] in ("valid", "accepted") and x["text"] == "current"]
    cut = list(bd.glob("*.killed-*")) or any(x["state"] == "stopped" for x in seeds.values()) \
        or ((bd / "size").is_dir() and not (bd / "size" / "size.json").is_file()) \
        or ((bd / "synth").is_dir() and not (bd / "synth" / "vtr.json").is_file() and not p["cache"])
    if done or cut:                                # a run of this build did not end
        nxt = next((str(k) for k, x in seeds.items() if str(k) not in done), "-")
        return "killed", f"next: {'seed ' + nxt if p['cache'] else 'synthesis'}; done: {', '.join(done) or 'none'}"
    return "unlaunched", "the synthesis cache is ready" if p["cache"] else ""


def last_kill(bd: Path) -> float | None:
    """The time of the last run of the build that a signal ended (its build.log), or None."""
    f = bd / "build.log"
    if not f.is_file():
        return None
    t = None
    for line in f.read_text(errors="replace").splitlines():
        if "a signal ended" in line:
            t = time.mktime(time.strptime(line[:19], "%Y-%m-%d %H:%M:%S"))
    return t


def record_queue(root: Path, rows: list, jobs: int, min_free: float, note: str = "") -> str:
    """The record of the queue (work/vtr_run/queue.txt): one line of counts, then the builds of each state."""
    by = {k: [r for r in rows if r[3] == k] for k in STATES}
    head = (f"{time.strftime('%Y-%m-%d %H:%M:%S')}  " + ", ".join(f"{k} {len(by[k])}" for k in STATES if by[k])
            + f" ({len(rows)} builds); at most {jobs} run, launch when {min_free:g} GiB or more is free "
            f"({free_gib():.0f} GiB now){note}")
    lines = [head, ""]
    for k in STATES:
        if by[k]:
            lines.append(f"{k} ({len(by[k])}):")
            lines += [f"  {label(v, s, dm):<22} {n}".rstrip() for v, s, dm, _, n in by[k]]
            lines.append("")
    text = "\n".join(lines)
    write(root / "queue.txt", text + "\n")
    return text


def queue(jobs: int, min_free: float, root: Path, show: bool = False, backoff: float = 30) -> int:
    """The queue of the plan: each pass (30 s) finds the state of each build and writes queue.txt. While fewer than
    `jobs` builds run and `min_free` GiB or more is free, it starts the next build (build.py run, its own session):
    the killed builds first, then the unlaunched builds, each the largest first. A build that a signal ended in the
    last `backoff` minutes waits (it would meet the same memory). A failed build waits for the user. It ends when no
    build runs and none is killed or unlaunched. show: one pass, no launch."""
    builds = plan_builds()
    tmp = Path(tempfile.mkdtemp(dir=STUDY / "work" / "tmp", prefix="queue_gen_"))
    cur = {b: status.current(b[0], b[1], b[2], tmp / f"{b[0]}_{b[2]}_{b[1]}", n=N) for b in builds}
    shutil.rmtree(tmp, ignore_errors=True)
    logf = open(root / "queue.log", "a")
    while True:
        rows = [(v, s, dm) + state(v, s, dm, cur[(v, s, dm)], root) for v, s, dm in builds]
        for i, (v, s, dm, st, n) in enumerate(rows):
            k = last_kill(status.build_dir(v, s, dm, root)) if st == "killed" else None
            if k and time.time() - k < backoff * 60:
                rows[i] = (v, s, dm, st, n + f"; waits after a kill until {time.strftime('%H:%M', time.localtime(k + backoff * 60))}")
        if show:
            print(record_queue(root, rows, jobs, min_free))
            return 0
        running = sum(1 for r in rows if r[3] == "running")
        todo = [r for r in rows if r[3] == "killed" and "waits after a kill" not in r[4]] \
            + [r for r in rows if r[3] == "unlaunched"]
        waiting = any("waits after a kill" in r[4] for r in rows)
        note = ""
        while todo and running < jobs:
            if free_gib() < min_free:
                note = f"; waits: {free_gib():.0f} GiB free"
                break
            v, s, dm, st, _ = todo.pop(0)
            bd = status.build_dir(v, s, dm, root)
            bd.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, str(Path(__file__).resolve()), "run", v, str(dm)] + ([] if v == "dsp" else [s]) \
                + ["--root", str(root)]
            p = subprocess.Popen(cmd, stdout=open(bd / "run.out", "a"), stderr=subprocess.STDOUT, start_new_session=True)
            logf.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} started {label(v, s, dm)} ({st}): pid {p.pid}, "
                       f"{free_gib():.0f} GiB free\n")
            logf.flush()
            running += 1
            time.sleep(20)                          # the new build takes its lock before the next count
        record_queue(root, rows, jobs, min_free, note)
        if running == 0 and not todo and not waiting:
            logf.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} the queue is at its end\n")
            return 0
        time.sleep(30)


def mem(root: Path) -> int:
    """The memory now of each build that runs: the sum of the resident memory of the processes that work in its
    folder, and the free memory of the machine."""
    use = {}
    for p in Path("/proc").glob("[0-9]*"):
        try:
            cwd = Path(os.readlink(p / "cwd"))
            rss = int((p / "statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            continue
        if root in cwd.parents:
            rel = cwd.relative_to(root).parts
            k = "/".join(rel[:2] if rel[0] == "dsp" else rel[:3])
            u = use.setdefault(k, [0, set()])
            u[0] += rss
            n = 2 if rel[0] == "dsp" else 3
            u[1].add(rel[n] if len(rel) > n else "the build folder")       # the unit: elab, synth or a seed
    for k, (b, units) in sorted(use.items(), key=lambda x: -x[1][0]):
        print(f"{k:<24} {b / 2**30:>7.1f} GiB  in {', '.join(sorted(units))}")
    info = dict(ln.split(":") for ln in Path("/proc/meminfo").read_text().splitlines())
    gib = lambda k: int(info[k].split()[0]) / 2**20                             # noqa: E731
    print(f"{len(use)} builds run, {sum(b for b, _ in use.values()) / 2**30:.1f} GiB; the machine: "
          f"{gib('MemAvailable'):.0f} GiB free of {gib('MemTotal'):.0f} GiB")
    return 0


def smoke_test(root: Path) -> int:
    """A small circuit through run_build on the 128x64 arch: the synthesis writes the cache, and seeds 11, 13 and 17
    run VPR only from it. Prints the records."""
    variant, size, dm = "smoke", "128x64", 8
    bd = status.build_dir(variant, size, dm, root)
    (bd / "gen").mkdir(parents=True, exist_ok=True)
    path = bd / "gen" / "smoke_top.v"
    path.write_text(SMOKE_V)
    src = dict(path=path.resolve(), top="smoke_top", expected=dict(dpe=0, dsp=0), arch=Path(run.arch.both(128, 64)).resolve())
    rc = run_build(variant, size, dm, root, src=src)
    print(f"\nsmoke records (exit {rc}):")
    for seed in status.SEEDS:
        f = status.seed_dir(variant, size, dm, seed, root) / "vtr.json"
        if not f.exists():
            print(f"  {f.parent}: no record")
            continue
        r = json.loads(f.read_text())
        fl = r.get("flow") or {}
        print(f"  {f.parent}: ok {r['ok']}, cache used {r['cache_used']}, stage {fl.get('stage')}, Fmax {fl.get('fmax_mhz')}, "
              f"resources {fl.get('resources')}")
    return rc


def seed_list(text: str) -> tuple:
    """The seeds of `run --seeds`: positive integers, comma separated, each one time."""
    try:
        seeds = tuple(int(x) for x in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"seeds must be integers, comma separated: {text!r}") from None
    if not seeds or any(s <= 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError(f"seeds must be positive and each one time: {text!r}")
    return seeds


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("list", "launch"):
        p = sub.add_parser(name)
        p.add_argument("--impl")
        p.add_argument("--dm")
        p.add_argument("--xbar")
        p.add_argument("--root", default=str(status.RUN))
        if name == "launch":
            p.add_argument("--jobs", type=int, default=0, help="builds at one time (default: all)")
            p.add_argument("--dry", action="store_true")
    p = sub.add_parser("run")
    p.add_argument("impl", choices=status.NAMES)
    p.add_argument("dm", type=int)
    p.add_argument("xbar", nargs="?", default=status.REF)
    p.add_argument("--root", default=str(status.RUN))
    p.add_argument("--dry", action="store_true")
    p.add_argument("--seeds", type=seed_list, default=status.SEEDS,
                   help="the seeds in order, comma separated (default 11,13,17; an extra seed needs the user's go)")
    sub.add_parser("mem").add_argument("--root", default=str(status.RUN))
    p = sub.add_parser("queue")
    p.add_argument("--jobs", type=int, default=20, help="builds that run at one time, each process counted")
    p.add_argument("--min-free", type=float, default=0, help="GiB of free memory needed to start a build (0: no check)")
    p.add_argument("--show", action="store_true", help="write and print the record, start nothing")
    p.add_argument("--backoff", type=float, default=30, help="minutes that a killed build waits before its new start")
    p.add_argument("--root", default=str(status.RUN))
    sub.add_parser("smoke").add_argument("--root", default=str(SMOKE_ROOT))
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    if a.cmd == "run":
        return run_build(a.impl, a.xbar, a.dm, root, seeds=a.seeds, dry=a.dry)
    if a.cmd == "smoke":
        return smoke_test(root)
    if a.cmd == "mem":
        return mem(root)
    if a.cmd == "queue":
        return queue(a.jobs, a.min_free, root, a.show, a.backoff)
    split = lambda t, f=str: [f(x) for x in t.split(",")] if t else None      # noqa: E731
    builds = plan_builds(split(a.impl), split(a.dm, int), split(a.xbar))
    if a.cmd == "launch":
        return launch(builds, a.jobs or len(builds), root, a.dry)
    for v, s, dm in builds:
        print(f"{label(v, s, dm):<22} {status.build_dir(v, s, dm, root)}")
    print(f"{len(builds)} builds, seeds {', '.join(map(str, status.SEEDS))} in order in each")
    return 0


if __name__ == "__main__":
    sys.exit(main())
