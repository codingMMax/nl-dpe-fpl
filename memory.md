# memory.md — durable repo facts (background; the repo wins on a conflict)

## Layout and commands (2026-11-03, branch nifa++)
- Three folders, `rtl/` `sim/` `dse/`, plus `work/` (gitignored); the map in `README.md`. The smoke `bash dse/smoke.sh`
  (a minute, no VTR; `MPL_PYTHON` names a Python with matplotlib, the author's is
  `/mnt/vault0/jiajunh5/miniconda3/bin/python`). The published pipeline `bash dse/run_all.sh` runs on the legacy
  simulator and rewrites `dse/results/`; rehearse with `DSE_RESULTS=/abs/copy`. Tests: `python3 sim/legacy/f2_check.py`
  (the ten legacy tests), `python3 sim/tests/test{Core,Schedule}.py`. Gates: `rtl/tools/{check_twins,lint_rtl,
  check_head_params}.py`, `dse/vtr/gen_arch.py --check`; `--self-test` on `dse/{data,rank,breakdown,fc_breakdown,
  attn_phases,results_page,config_table,price}.py` and `dse/vtr/{vtr_dse,dse_watch,dse_resume}.py`.
- VTR: `python3 dse/vtr/vtr_dse.py [--elab-only | --build SHAPE@RxC | --aggregate | --self-test]` (hours; the user's
  go; run folders `work/vtr/dse/<build>_<hash12>/`, the hash of circuit + arch XML, so an RTL edit renames every
  folder; log `work/dse/vtr_dse.log`); `dse/vtr/smoke.py --module dimm|head --point <name>` for one module;
  `dse_watch.py --pid`, `dse_resume.py --scan | --rerun`. Tools: VTR at `$VTR_ROOT` (default
  `/mnt/vault0/jiajunh5/vtr-verilog-to-routing`), iverilog, yosys. The 290 GB of run folders of the 2026-10-23/26 sweep
  are on the author's machine in `/mnt/vault0/jiajunh5/nl-dpe-fpl-main-leftovers/v3/work/`, not in a clone; the frozen
  tables need none of them.
- Python 3.10+ and numpy for everything; matplotlib for the figures only.
- `atlas/` (2026-11-03): the ATLAS flow as a submodule, branch `nl-dpe`; scope `docs/atlas_support.md`, decisions
  `LEDGER.md` Open items 6. The author's folder `/mnt/vault0/jiajunh5/nl-dpe-fpl` checks out this branch. Main's
  gitignored run outputs, which a switch does not remove (old `dse/` runs, `archive/`, `benchmarks/`,
  `softmax_study/`, `rtl_flow/`, `v3/work/`), were moved to `/mnt/vault0/jiajunh5/nl-dpe-fpl-main-leftovers/`.
- `dse/data.py --check-old` compares `results/old/` with its git sources byte for byte (commits `5287081`, `958ce53`
  on `main`'s history); `attn_phases.py --write old` extracts the old simulator from git `958ce53` into `work/`.

## Invariants
- **The crossbar pass** (`rtl/spec/xbar.md`, 2026-10-22): one bit plane of $R$ rows in per cycle, one plane of $C$
  columns out; 8 planes; load 0–7, fire 1–8, ACAM at 9, drain 10–17; 18 cycles alone, a new pass every 10, the same at
  every $R \times C$. The extent (rows and columns in use) changes values and energy, never time.
- **Pass energy** (2026-10-17): a pass fires the whole array (cells, the ACAM on every column, output buffer and drain
  at full $R \times C$) and reads only the rows in use; the port is priced per bit moved, 0.0012375 pJ/bit = 0.0495/40
  (2026-10-23); Azure-Lily's 16-bit port at the same price per bit is 2.5× below the legacy per-word price (intended,
  2026-10-30).
- **The tile** (2026-10-22/27): $H = \lceil \max(R + 7, C + 5)/60 \rceil$ rows of 60-pin cells, $W$ from the logic
  (cells, ACAM, $R$ input-buffer bits + $8C$ output-buffer bits at 0.1729 µm² per bit, no DAC) plus COFFE's local input
  crossbar, over 2239 µm² cells; 512×128 is 2×9 (3×9 before 2026-10-27; its VTR metrics are the 3×9 runs', no re-run).
- **VPR's counts are the reference** (2026-10-26): the memory-block prediction is an estimate, not a gate.
- **Fmax** = the mean of seeds 11/13/17 at channel width 300; FC-2048x256@512×64 routes on 6 of 20 seeds (towers of 2×9
  tiles jam), its Fmax is the mean of 11/31/47 (the user's pick; `vtr_dse.SEED_PICK`). More seeds only by the user's
  word, per build; no wider channel for one build.
- **The C = 64 attention front (128×64 → 256×64 → 512×64) is no evidence that R matters**: cycles agree within 0.2 %,
  area rises with R, and the Fmax gaps (1.9–4.4 %) sit inside the seed noise (sd 7.2 %). Say "C = 64; R not resolved;
  128×64 the smallest".
- **FC Fmax is set by the gemm's drain-valid AND** (`plane_v = &tile_regfull`), whose wire grows with the crossbar
  count, not by the adder tree (registered at every level).
- **The critical path is not a latency breakdown**: it is the one chain of waits that set `done` (it sums to T), but
  the stages overlap (busy 2.4–3.8× T); read it beside each stage's busy time.
- **Launch only on an explicit go**: a message about run settings is not a go.

## Settled decisions (deliberately resolved; do not re-raise unless demonstrably insufficient)
- 2026-10-28 **simulator-v2's goal** (user): generality over workloads and operators and ease of use first; 10–15 %
  cycle difference to the RTL is acceptable; no RTL-exact rules re-proposed for `sim/`.
- 2026-10-27 **Breakdowns**: bars are the config's G over the lowest config's, split by part; every share is the
  geometric mean over the family's shapes scaled to 100 %, FC too; the critical path at four stages (GEMM, $QK^T$,
  softmax, PV).
- 2026-10-27 **One buffer entry is 8 bits** (0.1729 µm² per bit); **no DAC** in area or energy (< 1 %).
- 2026-10-23 **64×64 is a DSE config** and the functional-validation size; **one arch folder, one set of result files**:
  the sweep writes `results/new/*_vtr_results_new.csv` in place; never a parallel results path.
- 2026-10-23 **DIMM rule C** (R ≥ 2I): the EXP crossbar's weights are the identity stacked twice and its row sum is the
  log-domain add; square arrays keep the bit-serial adders. $N_E = d$ (2d before), $N_{EP} = 2d$.
- 2026-10-18 **Drain timing = all C columns** in the simulator; the RTL keeps the early stop.
- 2026-10-14 **R1–R8**: one module one folder (now one file per twin side), composition not re-implementation (no glue
  logic; `att_ctrl` is the only attention-specific logic), gate ladder per module, one ledger, docs first, one behavior
  model per module, weights preloaded never strobed. The attention row is one head with no output projection and no
  `NH`; build-time $n$; the mapping is fixed (no search) for every shape.
- 2026-10-08 **Kernel RTL pattern**: instantiate `dpe` directly in the kernel top's generate loop; weights through
  sim-only `weight_in` / `weight_en` top ports; no per-crossbar wrapper. **Tile DIMM** with lock-step window engine,
  whole-word operand memories, one bank per accumulator.
- 2026-10-07 **Attention**: one engine shared by every head of every layer (projections dedicated per head and layer,
  weight-stationary); scores narrowed by a right shift of 5 with saturation; the sign of a log-domain operand from its
  log byte, $s(L) = L_7 \oplus \&L_{6:0}$; one dedicated LOG converter per operand; $B_q = S = \min(n, I)$; the
  FlashAttention o-carry on dedicated EXP and LOG groups; the P24 ACAM forms kept.
- 2026-10-05 **Hardline**: fix VTR problems by editing the RTL only; the flow is a black box.

## Pitfalls
- 2026-11-03 **`atlas/`'s submodule gemm-ip-gen is private** (`https://github.com/itsruthwik/gemm-ip-gen.git` in
  `atlas/.gitmodules`): `git submodule update --init --recursive` fails on it and aborts the whole update, leaving the
  other submodules cloned but not checked out. Before the nested update:
  `git -C atlas config submodule.gemm-ip-gen.url git@github.com:itsruthwik/gemm-ip-gen.git` (local, on every clone).
- `run_all.sh` rewrites the tracked files under `dse/results/` as it goes: run it on complete VTR tables only, or on a
  scratch copy. Restore a clobbered file with `git show HEAD:<path> > <path>`.
- Parmys aborts on a depth-1 memory (a one-word array, `reg [I-1:0] m [0:0]`): keep arrays at depth ≥ 2 or make the
  word a register in a generate branch; and on arrays with 1 write / many reads: use 1W/1R banks or flat registers.
  Yosys collects a 2-D register array written in a clocked loop into one many-port memory (the GEMM's tree before
  2026-10-15): one wide register indexed by loop counters. The elaboration check (`vtr_dse.py --elab-only`) lists the
  inferred memories before a long run.
- `equivalent="full"` on the crossbar tile's data pins makes VPR abort after routing (`post_routing_pb_pin_fixup`):
  the arch XMLs declare `equivalent="none"` (`gen_arch.py --check`).
- A `!`-prefixed launch runs in the terminal's foreground and dies with an interrupt: long runs go
  `setsid nohup ... >> log 2>&1 < /dev/null &` with the Python's pid from an anchored `pgrep -f "^python3 ..."`;
  `until ! pgrep -f PATTERN` loops match themselves, wait on a pid or a result file.
- The VTR driver's memory gate learns its reserve from the run's own peaks: seven 512×256 head VPRs at once (17.6 GiB
  each) exhausted the machine; cap `--vpr-max` low when I = 256 heads are in the run; `dse_resume.py` reruns a killed
  stage from its files.
- Icarus and combinational trees: part-select assigns into one shared vector make 64×64 DIMM cases take > 25 min;
  give each element its own net. `rtl_gate2.py` reuses a compiled testbench in `--work` (`.ok` stamp): a fresh `--work`
  after an RTL or testbench edit. Testbench `+VDIR` buffers hold 128 characters: pass paths relative to the work dir.
- Changing `dse/space.py CONFIGS` ripples into literal counts in `data.py`, the self-tests, `plot_dse.py`'s grid and
  the pages: grep them. Page prose that states a data pattern is computed from the data and asserted in the script;
  compute every number from `dse/results/`, never type one in. One more `fig.canvas.draw()` moves matplotlib's
  constrained layout and changes every PNG.
- Verilator on this RTL: `--default-language 1364-2005`, `--unroll-count >= C`; a 64×64 config with 128-crossbar farms
  is ~750 MB of C++ and ~11 GiB per build; never more than ~3 builds at once.
