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
- `atlas/` (2026-11-03): the ATLAS flow as a submodule, branch `Max` (named `nl-dpe` until 2026-11-25); ATLAS's chart in `docs/atlas_tutorial.html`
  (artifact `WJMnKP5zaCH7qsHUBEeLEk`), the plan `docs/atlas_support.md` (steps 1–6 done 2026-11-22; step 7: Catapult
  and the SCVerify cosim passed 2026-11-26 on `en4230429l`, VTR not run), the IP design `docs/atlas_nldpe_ip.md` (both docs hold the latest form only; the
  history is in `LEDGER.md`). The rebuilt flow (committed 2026-11-23 on the branches now
  named `Max`: hls4ml-gemm `f5b3873`, gemm-ip-gen `494206b`, atlas `502bf31`; the remotes are `itsruthwik`'s, the
  user pushes): atlas `nldpe/{passes,models,graph_check,csim_check,rtl_check}.py` + `test_*.py` (no pytest: `cd atlas
  && .venv/bin/python -m nldpe.test_passes|test_graph_check|test_csim|test_rtl --out-dir <work folder>`),
  `example/nldpe/mlp.py [--R 128 --C 64 --M 1] [--check|--csim|--rtl] [--out-dir <dir>]`; gemm-ip-gen
  `src/targets/nldpe/{flow,package,rtl}.py`; 4
  small edits in ATLAS's own files (`registry.py`, `catapult_writer.py`, `build_lib.sh`, `run_atlas_flow.py`).
  INVOKED AS `tensor_slice` (user, 2026-11-22): the plain target `nldpe`, the size in its knobs,
  `ATLASConfig.Model: {Target: nldpe, Rows: R, Cols: C}` (NOT the names `nldpe_<R>x<C>`), by `run_atlas_flow.py
  --config example/configs/nldpe/mlp/config-files/mlp_nldpe_catapult_config.yml` or a script; the driver loads our
  passes for that target. atlas's `.gitignore` has `configs*`: the config example needs `git add -f`.
  Restarted from plain ATLAS on 2026-11-10: flow v1 (steps 1–6, its plan `docs/atlas_phase1.md`, its page
  `docs/atlas_flow.html`, code, tests, runs) is in `work/archive/nldpe_v1_20261110.tar.gz`; its README:
  `tar -xzOf <tar> work/archive/nldpe_v1_20261110_wiring/README.txt`. Atlas's frontend (hls4ml-gemm `convert` +
  `write`) and gemm-ip-gen are Python only: they run here in `atlas/.venv` (`make setup`, 2026-11-04: Python 3.12,
  TensorFlow 2.21, Keras 3.15; run it with `PIP_CACHE_DIR` and `TMPDIR` under `work/`). HLS (Catapult only since
  2026-11-04) is on `en4230429l` only; without it the driver's build step [3/3] raises "Catapult HLS installation not found"
  after gemm-ip-gen, whatever the csim/synth flags; `--codegen-only` stops after write (read from the code,
  2026-11-10). A relative `OutputDir` in a config lands in `atlas/outputs/`; give an absolute one under `work/`. The
  author's folder `/mnt/vault0/jiajunh5/nl-dpe-fpl` checks out this branch; main's gitignored run outputs were moved
  to `/mnt/vault0/jiajunh5/nl-dpe-fpl-main-leftovers/`.
- `dse/stage1/data.py --check-old` compares `dse/results/stage1/old/` with its git sources byte for byte (commits
  `5287081`, `958ce53` on `main`'s history); `dse/stage1/attn_phases.py --write old` extracts the old simulator from git
  `958ce53` into `work/`. (2026-12-04: stage 1 moved to `dse/stage1/`, stage 2 is `dse/stage2/`; `dse/README.md` maps it.)
- 2026-11-13 `dsp_study/` (the DSP / Hybrid / DPE-based head comparison; plan `dsp_study/exp.md`): a shape is a head name
  or `<n>x<d_model>x<d>`, `sweep` = the plan's 15 shapes; `scripts/run.py sweep sim --variant dpe --blocks attention
  --shapes sweep --dpe 128x64` (DPE cycles, the legacy simulator, 2 min); `scripts/dsp_cycles.py check | sweep` (the
  Hybrid and DSP-only cycle model); `tb/test_mapping_shapes.py`, `tb/test_dsp_cycles.py`, `scripts/check_modules.py`
  (the gates); `tb/check_core.py` (the core's regression, 49 cases, about 10 min at `--jobs 6`). Plots need
  `atlas/.venv/bin/python` (matplotlib).
- 2026-12-04 the tree was committed on the user's request (push pending; the user pushes): dsp_study in 5 commits
  `73b46bf` (full precision D39/D40), `bcf008e` (EXP check D38), `6fdca5f` (accuracy D41-D47, D49, with the user's
  ACAM params.txt + zip, 1.8 MB), `a39102a` (page charts D32-D37, D48, D50), `f10006e` (exp.md, READMEs); `adca1ab`
  (dse/ stage1 + stage2 move, another session's work, smoke ALL PASS first); `1c59654` (rtl/spec, sim path text);
  then memory.md + LEDGER.md. Pre-commit check for dsp_study: every `tb/test_*.py` (14 files, 178 tests) and
  `scripts/check_modules.py`. Open: CLAUDE.md, README.md, LEDGER.md and some specs still name `dse/docs/` and other
  old stage-1 paths (text only; code references are docstrings).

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
- 2026-11-03 **The NL-DPE flow inside ATLAS** (user; corrects the same evening's "a backend that skips HLS"):
  Keras → hls4ml + our passes (label each node GEMM with stationary weights, DIMM, softmax, activation or other; fuse
  a GEMM with the activation after it into one tile when $K \le R$, the ACAM applying it) → our RTL templates as IPs
  (wrapper, black-box binding) for those four, hls4ml C++ for the rest → HLS (Catapult; Vitis dropped 2026-11-04) → the
  complete RTL → VTR. The spec defines the numerics and our oracle is the golden (no HGQ2 bit-exact claim for
  `nl_dpe`); a requant shift in the ACAM is a later design question, never a gate (`docs/atlas_support.md` §3–§5).
  The user's later calls, all kept by the restart: the oracle's numerics as they are, no rescaling at IP boundaries;
  every activation a new ACAM form (a case); no bias (every example `use_bias=False`, no `QBatchNormDense`; a `Gemm`
  with `has_bias` rejected); our code in a subfolder of each module it extends (the IP target gemm-ip-gen
  `src/targets/nldpe/`, names `nldpe_<R>x<C>`; the passes through hls4ml's public API and the config's `Flows`),
  each module on its own `Max` branch (named `nl-dpe` until 2026-11-25); an unfused activation in soft logic, later on an identity tile (all
  2026-11-04). The goal is a correct run of the ATLAS flow with NL-DPE in it; the oracle (a simple model of NL-DPE,
  no device quantization or numerical error) is the only reference, nothing is compared with Keras, accuracy is a
  later study; we annotate the graph atlas's `convert` makes; values at NL-DPE nodes are 8-bit codes, their scale
  ignored, a wider input or weight rejected; D2 = an auto layout on `dse/vtr/arch/nl_dpe_<R>x<C>_auto.xml` (the
  fabric is not studied); 128×64 first, size-generic; our RTL always copied from `rtl/`, never rewritten without the
  user's approval; plans short (boundary, one step table) — the user found long ones tedious (all 2026-11-04). A
  GEMM with $M > 1$ rows is our multi-pass GEMM, invoked as $[M, K, N]$: one model input is $M$ passes back to back,
  row $m$ of $Y$ from pass $m$; each step ends with a command that prints its result; whole-model latency is left for
  now (2026-11-05). The C++ stage is the generated HLS code: each GEMM an annotated call to our IP (the fused
  activation in the annotation), the rest hls4ml's regular code (2026-11-05). The MINIMUM ATLAS FLOW (2026-11-06):
  atlas's chain as it is, convert → write → gemm-ip-gen → build; our target is a gemm-ip-gen target like every GEMM
  target (never bypass gemm-ip-gen); no files of ours in a project beyond `gemm_pkg/` and the keys in
  `gemm_config.json`. 2026-11-10 (user): RESTART FROM PLAIN ATLAS, v1 archived (Layout above). 2026-11-22 (user):
  THE FLOW = `docs/atlas_support.md` (the plan, which replaced the scope): convert + our passes (R×C from the target
  name) → the graph check on `sim/` (values vs the oracle, cycles per GEMM; v1's stage A, back) → write → our
  gemm-ip-gen target writes ATLAS's `ccore` class per GEMM: a C++ model of NL-DPE for C simulation (REVERSES "no C++
  version of the simulator"; replaces the hybrid co-simulation) and an `ac_blackbox` of our core RTL → Catapult,
  cosim, VTR on approvals.
- 2026-11-04 **Review of v1's plan, round 1: what still holds** (`/arch-review`, accepted by the user): no Keras check
  and no stock-hls4ml reference (the oracle is the only reference; do not re-propose); no pricing with `sim/` beyond
  a GEMM's cycles (narrowed by the user 2026-11-05); atlas's ccore header waits for the RTL wrapper's spec (until
  then the IP entry is a black box with a backend hook, no C++ model); `acam_form` is not a knob (the target reads it
  from the raw manifest, as cmvu does); the HLS step needs no `dpe` stub and no `HARD_BLOCK_MODULES` entry (the twins
  instantiate `dpe` bare, as in the DSE).
- 2026-10-28 **simulator-v2's goal** (user; the simulator is `sim/` now): generality over workloads and operators and
  ease of use first; 10–15 % cycle difference to the RTL is acceptable; no RTL-exact rules re-proposed for `sim/`.
- 2026-10-27 **Breakdowns**: bars are the config's G over the lowest config's, split by part; shares are geometric
  means over the family's shapes, FC too; the critical path at four stages. **One buffer entry is 8 bits**; **no DAC**.
- 2026-10-23 **64×64 is a DSE config** and the functional-validation size; **one arch folder, one set of result files**:
  the sweep writes `results/new/*_vtr_results_new.csv` in place; never a parallel results path.
- 2026-10-23 **DIMM rule C** (R ≥ 2I): the EXP crossbar's weights are the identity stacked twice and its row sum is the
  log-domain add; square arrays keep the bit-serial adders. $N_E = d$ (2d before), $N_{EP} = 2d$.
- 2026-10-18 **Drain timing = all C columns** in the simulator; the RTL keeps the early stop. 2026-10-14 **R1–R8**: one module one folder (one file per twin side), composition not re-implementation (`att_ctrl`
  the only attention-specific logic), gate ladder per module, one ledger, docs first, one behavior model per module,
  weights preloaded never strobed. The attention row is one head, no output projection, build-time $n$, fixed mapping.
- 2026-10-08 **Kernel RTL pattern**: instantiate `dpe` directly in the kernel top's generate loop; weights through
  sim-only `weight_in` / `weight_en` top ports; no per-crossbar wrapper. **Tile DIMM** with lock-step window engine,
  whole-word operand memories, one bank per accumulator.
- 2026-10-07 **Attention**: one engine shared by every head of every layer (projections per head and layer,
  weight-stationary); scores right-shifted by 5 with saturation; a log operand's sign $s(L) = L_7 \oplus \&L_{6:0}$;
  one LOG converter per operand; $B_q = S = \min(n, I)$; the o-carry on dedicated EXP and LOG groups; P24 forms kept.
- 2026-10-05 **Hardline**: fix VTR problems by editing the RTL only; the flow is a black box.

- 2026-11-13 **dsp_study** (the user; plan `dsp_study/exp.md`). Sweep: $n \in \{128, \ldots, 2048\}$ ×
  $d_{model} \in \{128, 192, 768\}$ at $d_{head} = 64$, crossbars 128×64 and 512×128. Long sequences: `attn_core` has
  deeper FIFOs (scores FIFO = the lead and one more block; the Hybrid's run 0 waits for `LEAD0`, `RPC = 10`).
  Simulations stay small: the regression and the smallest new case; large shapes use the cycle models
  (`dsp_cycles.py`, `dpe_cycles.py`). Output projection = `proj.v` with the sizes exchanged, glued in `attention.v`
  (block `attention_o`: `dsp_attention_o`, `hybrid_attention_o`, `dpe_attention_o`; buffers `o_rows`, `o_planes`); the
  DSP-only head does one pass after each softmax run. Structure: the three folders have the same five files; a head
  file holds only the head's modules (`gen.py` `STUDY_DEPS`); `design_notes.md` holds only work not built.
- 2026-11-15 **dsp_study design** (the user; `dsp_study/exp.md` section 4 and D11; the design from now on). 15 builds, each
  at $n = 128$ (3 DSP-only, 6 Hybrid, 6 DPE-based), seed 11, ONE flow run each; $n$ is a parameter of the cycle model
  only. The K and V block memories, the FIFOs and the weights are IN the head, and the RTL has no other memory mode
  (the parameter `EXT` and the ports `xm_o` / `xm_i` went out on 2026-11-15 on the user's word). One DSP-only
  head for each $d_{model}$, at the 128×64 tiling, on the FPGA with no DPE column (`arch/original_auto.xml`, target
  utilization 0.11: VPR's own size leaves too few spare DSP sites). DSP-only weights are in BRAMs with no load logic
  (write enable `w_we`). A head file `<variant>/attention.v` holds the head's modules only and instantiates the
  modules of `proj.v`, `dimm.v`, `softmax.v`: all three folders, no exception without the user's word (gates:
  `check_modules.py` check 4, `tb/test_gen_top.py`). The DPE-based head thus uses `dpe/softmax.v` (two clamps as bit
  tests); `dpe/dimm.v`, `att_ctrl` and `att_head` are rtl/vtr's text with no edit. Retries need approval: before a go, state the
  highest number of flow runs of one build, with time and memory.

## Pitfalls
- 2026-11-04 **Testing a rule with several conditions**: a hand-made case can be refused by a later condition and
  prove nothing about the one it names: drop one condition at a time and see the test fail (into an hls4ml pass:
  replace the registered pass's `transform_func`).
- 2026-11-04 **Adding passes to hls4ml from outside (worked in v1)**: `register_pass` + `register_flow` with
  `requires` = the default flow's parts up to the anchor, then `Flows = [ours, 'catapult:ip']` in the hls4ml config;
  unknown keys under `Model` survive; a model pass returns true once applied; hls4ml and atlas edit the caller's
  config in place: deep-copy before adding keys.
- 2026-11-04 **hls4ml graphs (measured in v1)**: a GEMM with a second reader gets a `Clone` node after it; a
  weight type follows the weights and an unquantized ReLU gets a wide unsigned type, so check "fits a signed 8-bit
  code", never "is 8 bits wide"; Keras's initial weights round to 0 on the integer grid: seeded integer weights.
- 2026-11-04 **hls4ml (atlas's hls4ml-gemm)**: `compile()` calls `write()`, which rewrites `build_lib.sh` from its
  template (v1's env-var hook, `HLS4ML_EXTRA_CFLAGS`) and `gemm_config.json` without keys of ours (v1 put them back
  after each `compile()`); it dlcloses the previous library, so a test must not leave `_top_function_lib` pointing
  elsewhere; the fallback GEMM (no `GEMM_IP_HEADER`) sums in `accum_t`, so the functional check must make sure the
  library holds our IP's call (v1 looked for `nldpe_set_backend`).
- 2026-11-05 **The oracle and hls4ml's GEMM (measured in v1; logs in the archive's `work/atlas/`)**: the oracle is
  `gemm_ref.compute_gemm(W [K,N], X [M,K], R, C)` → `(S, out8)`, REGULAR only and independent of the tiling; a fused
  GEMM is `nldpe_ref.acam_transform(compute_y(W, X), MODE_ACTIVATION)`; hls4ml stores weights $N \times K$. Fusing
  changes the values: fused $\mathrm{trunc8}(\max(s, 0))$ (can be negative), unfused
  $\max(\mathrm{trunc8}(s), 0)$. gemm-ip-gen takes listed target names only (`registry.py`; v1 added `_NLDPE`). A Keras Dense
  on a 2-D input ($M$ rows of $K$) is one `Gemm` with `gemm_m` $= M$: our multi-pass GEMM (`rtl/spec/gemm.md` §1, §5,
  the oracle); `gemm_stream_const_weights` reads `gemm_m` rows per call, a row possibly in several beats.
- 2026-11-05 **Weights and temp folders (v1)**: hls4ml keeps a Dense's GEMM weights $N \times K$ and an EinsumDense's
  $K \times N$ (the node's `_original_type`; `hls4ml/writer/gemm_ip_weights.py`). `TMPDIR` is under `work/`, inside
  this repository: a test that needs a folder outside the repository cannot use a temp folder.
- 2026-11-05 **The simulator has a value path**: `sim/core.py` `Core('nl_dpe', rows, cols).program(W, mode)` (modes
  `identity`, `relu`, `exp`, `log`; up to rows × cols weights) then `.run(x)` (one int8 vector, bit plane by bit
  plane; returns `cols` bytes and a cycle count). `sim/kernel.py` `GEMM(core, K, N, mode)` maps itself (`v`, `h`,
  `crossbars`) and prices, with no values (nor `sim/gemm.py`), so the caller composes a GEMM's
  crossbars (v1: `nldpe/simulator.py`). `kernel.py` imports `core` and `utils` by name: import with `sim/` on `sys.path` for that moment, then
  pop the three names from `sys.modules` (and restore others'), `sys.dont_write_bytecode` set. Before saying
  "nothing else computes this", check `sim/`. The kernel takes no $M$: its unit is one row and `cycles(n)` is
  latency $+ (n - 1) \times$ interval. Never flatten $M$ into the test batch: a GEMM gets one model input's $X$ of
  $M$ rows.
- 2026-11-06 **The IP target and the project (v1)**: hls4ml's `write()` leaves `<output_dir>.tar.gz` beside the
  project: a test's project goes inside its temp folder. A gemm-ip-gen target reads its own manifest keys from the
  raw entry in `normalize_config`; a declared knob would let ATLASConfig override the graph. The `blackbox` field of
  `gemm_config.json` (`<layer>_core`, `gemm_pkg/<layer>/<layer>_core.v`) is hls4ml-gemm's name for the IP's RTL:
  the RTL wrapper goes there. The user found v1 too complex twice (checks and reports beyond the plan, 2026-11-06;
  files, 2026-11-10): keep each step at the plan's checks, the rest as tests, and add the fewest files. Exports do
  not outlive a Bash call: every Python command carries `PYTHONDONTWRITEBYTECODE=1 TMPDIR=...`.
- 2026-11-22 **The rebuilt ATLAS flow, facts from the code**: a ReLU in atlas's HGQ2 example is a `UnaryLUT`; ours
  (`keras.layers.Activation('relu')` after a `QDense`) is an `Activation`. A `Gemm` node has `gemm_m`, `n_in` ($K$),
  `n_out` ($N$), weights $N \times K$ when `_weights_transposed_for_gemm`. gemm-ip-gen: the CLI's `--target` uses
  `choices=TARGETS`; `_normalize_config_items` keeps a fixed key list (a target reads its own key from the raw
  manifest) and `package()` gets fixed keys plus the target's knobs (a knob with default `None` is not overwritten
  by run_atlas_flow's merge; our `configure()` rejects `Mode` in ATLASConfig). hls4ml's `trace()` builds the library
  again and needs each layer's `trace` attribute: keep `GEMM_IP_CFLAGS` set through it. `dpe` (sim twin) clears
  `mode_q` on reset and latches `nl_dpe_control` only on a weight strobe; the testbenches preload after reset
  (`rtl/tb/top/tb_att_head.v`), so a fused ReLU is a preload, not a `gemm_top` parameter. Importing
  `run_atlas_flow` writes `atlas/temp_space/tf_import.log`: set `ATLAS_TF_LOG` under `work/`.
- 2026-11-22 **The NL-DPE core RTL for ATLAS** (`targets/nldpe/rtl.py`): `gemm_top` has no clock enable, so the
  core runs in every clock and queues the rows in flight (`QD` $= \lceil$ `CORE_LAT` $/10 \rceil$) for the calls
  (`en`); `tensor_slice` freezes on `en` low. Measured in Icarus at 128×64: `CORE_LAT` $= 19 + L_W$ calls (20 / 21
  / 22 for $V$ = 1 / 2 / 3), $M$ rows in $10(M - 1) +$ `CORE_LAT`. A package's simulation core names its hex files by absolute path
  (`gen_core(..., hex_dir=)`, 2026-11-26): SCVerify's Questa runs in the project folder, and with bare names the
  weights stayed 0 and the first cosim failed (6 of 8 frames). yosys on the VTR core warns that it resizes the black
  box's `data_in` (default parameters of `(* blackbox *) dpe`): harmless for the crossbar count.
- 2026-11-29 **The one-folder ATLAS example** `atlas/example/nldpe/mlp_flow/` (user's layout): `./run.sh`
  [`--new-inputs`]; `input/` = all inputs, `output/` = HLS C++ + `rtl/myproject_{sim,vtr}.v` (complete design, one
  file each) + `summary.txt`, in git, always one complete Catapult run; `out/` ignored. The core RTL is
  `gemm_<R>x<C>_<K>_<N>` (user: no layer names in RTL), one per shape, instance parameters `M`, `MODE`, `WSET`
  (`ac_blackbox().parameter()`); preload files `weights/w<WSET>_<v>_<h>.hex`. The C++ header, class and entry of a
  GEMM are `gemm_<R>x<C>_<K>_<N>_w<WSET>` (`.h`, `_ccore`, `_stream_const_weights`; user: no layer names in file
  names); the manifest maps a layer to them (`header`, `ccore`). Without Catapult `run.py` prints `[ERROR] No Catapult
  backend found on this machine`, lists the files of the run and exits 1. The testbench writes C outputs into
  `rtl_cosim_results.log` too: never report it as an RTL check.
- 2026-11-29 **Catapult reads `ac_blackbox().verilog_files(...)` relative to the C++ header's folder**: a core
  outside that folder gives "Concat netlist is incomplete" and SCVerify's make stops ("No rule to make target"). The
  nldpe header names its core by absolute path. `ac_blackbox().parameter(name, int)` works: Catapult writes
  `#(.M(32'sd1), ...)` on the instance.
- 2026-11-26 **Catapult on `en4230429l`**: `export MGC_HOME=/home/tools/siemens/catapult/Mgc_home`, `$MGC_HOME/bin` on
  `PATH`, `$MGC_HOME/pkgs/dcs_gcc/gcc-13.4.0/lib64` on `LD_LIBRARY_PATH`; the license comes from
  `SALT_LICENSE_SERVER`; Questa is `/opt/siemens/questasim/linux_x86_64`. No yosys and no VTR there, and
  `atlas/.venv` is Python 3.11. The cosim: `cd atlas && .venv/bin/python ../work/atlas/cosim/make_tb.py`, then
  `run_atlas_flow.py --config ../work/atlas/cosim/mlp_nldpe_cosim.yml --no-vtr` (about 5 minutes for the example
  MLP). `nldpe.test_*` need an absolute `--out-dir`. ATLAS's "cosim vs csim" log check is weak (the testbench
  writes the C outputs in both logs); read SCVerify's "comparison count" and "error count".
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
- 2026-11-13 dsp_study: `scripts/mapping.py` must mirror every RTL guard (`core_guard`): it said "ready" for shapes
  that `attn_core` refused. `dsp_gemm` needs a power-of-two column count (`N = NT·TN`), so $d_{model}$ 192 and 768
  as columns need 3 instances. Its column fetch takes `TN` cycles a tile (16 at 512×128, not 8). A stopped
  `check_core.py` case prints FAIL with `wrong` = the missing words + 8: read the count before calling it a failure.
- 2026-11-13 dsp_study checks, all small: `tb/check_attention_o.py --variant hybrid|dsp --NSEQ 32 --DM 96 --D 32`
  (seconds), `tb/check_dpe_oproj.py` (17 s), `tb/check_core.py --NSEQ 32 --D 32 --NL 0|1` (seconds). Comments: a file
  header of 15 lines at most, in Simplified Technical English; comment-only edits must leave the code identical
  (`rtl/tools/check_twins.normalized_lines`).
- 2026-11-13 A second Claude session on the same folder wrote `dsp_study/exp.md` while another edited it: check the
  file's state before a scripted edit, and keep one session per folder.
- 2026-11-13 dsp_study VTR cost (measured on the six-shape head builds, seed 11): the auto device has 65 grid cells
  for each DSP and VPR's peak memory is 0.13 MiB a grid cell (4,897 DSPs: 562×562, 40 GiB); synthesis (ABC, one
  core) is 65-80 % of a build (DSP-only $d_{model}$ 768: 3.9 h of 5.0 h). `run.py sweep vtr --jobs N` counts jobs,
  not memory. A build's tiles take the crossbar tile's cells from the arch file (`vtr.xbar_cells`: 6 / 18).
- 2026-11-14 dsp_study: `dsp_gemm` gives x at $K = 48$ (its X load needs $K$ a multiple of 32 when $K \ge 32$; the
  guard does not refuse it).
- 2026-11-16 dsp_study page and figure: a build with no result takes out ONLY its own bar or line. Page version 31
  showed "unavailable" for the two panels of d_model 768 because one of four series had no ratio, and the test had
  the same rule as the code (the user found it). Rule for a chart test: "each value that exists has its mark", from
  the data, never a copy of the drawing rule. Before a publish, render and LOOK:
  `atlas/.venv/bin/python dsp_study/scripts/render_page.py` (headless Chrome, PNG parts in
  `dsp_study/work/tmp/page_render/`, light and dark).
- 2026-11-16 **dsp_study Hybrid head = the kernels of the two other heads** (the user; `dsp_study/exp.md` D16). Three
  kernels (projection, DIMM, softmax), each with a DPE and a DSP implementation. `hybrid/proj.v` = `dpe/proj.v`
  (`gemm_top`), `hybrid/dimm.v` = `dsp/dimm.v`, `hybrid/softmax.v` = `dsp/softmax.v`, byte for byte; ONLY
  `hybrid/attention.v` holds glue (`xpose`, `pack`, the token input of `att_head`). Token and Y pins carry plane words,
  as the DPE-based head. `NL = 1`, `dsp_acam`, `dpe_proj` are out. `nl.v` stays (no head uses it). Gate:
  `scripts/check_modules.py` checks 4 and 5. A change in a kernel file is made in the source folder and copied.
  The Hybrid cycle model: 28 + L_W in, 28 out (`scripts/dsp_cycles.py`, equal to 5 simulated shapes). The 18 builds of
  this head (2026-11-16, 6 points x seeds 11, 13, 17, one flow run each, 11 to 18 min, logs
  `work/tmp/builds/d16_hybrid_*`) are ALL VALID. **The Fmax of a Hybrid point = the mean of its three seeds** (the
  user, `exp.md` D17; `head_sweep.mean_fmax`, `collect.merge`); from 2026-11-17 each head has three seeds (see below). Tiles 4,150 /
  4,202 / 4,444 at 128x64 (mean 130.6 / 129.4 / 111.0 MHz) and 6,279 / 6,309 / 6,488 at 512x128 (115.7 / 119.9 /
  104.6 MHz) for d_model 128 / 192 / 768; seed spread 2.3 to 11.1 % of the mean. Hybrid ADP ratio to DSP-only:
  0.025 to 0.31 over the 30 points (2026-11-17). All 15 points valid; values in `dsp_study/exp.md` section 6 (revision 36; the build history is in `dsp_study/work/archive/exp_rev35_2026-11-17.md`). Page version 37
  has `page.chart_trend` (the user, 2026-11-16): a row for each crossbar size, a panel for each d_model, FLOPs share
  behind, THROUGHPUT PER AREA in front (inference/s/tile = 10^6 / ADP, higher is better, not divided by DSP-only;
  `head_sweep.per_area`, CSV column `inf_s_tile`).
- 2026-11-16 dsp_study result pipeline: the record of a build is
  `work/runs/<variant>/<size>/attention_o_<shape>/ext0_seed<N>/vtr.json` (DSP-only: `ext0_original_seed11`), written
  by `work/tmp/builds/seed_build.py` (`--dry` prints the inputs; it refuses a folder that has a record), started
  through `launch_one.sh`. Results: `work/tmp/builds/update_results.sh` (collect -> `results/attention_o_n128.csv`,
  `scripts/head_sweep.py` -> `results/attention_sweep.csv`, 75 points, the figure, `scripts/page.py` -> the `gen:`
  blocks of `results/dpe_vs_dsp.html`, the two test files), then render, look, and publish (artifact
  `B7NRWjkF4TYCG8gq9gKWvw`, version 41; publish with `url`; charts and tables only).
  **2026-11-17: EACH of the 15 points = three seeds (11, 13, 17) of one source text, Fmax = their mean** (the user,
  `exp.md` D17: "all points should have 3 seeds"). 27 builds of the DSP-only and DPE-based heads, 2026-11-16 17:34
  to 2026-11-17 11:22, all valid, one flow run each, up to 13 at one time (logs `work/tmp/builds/s2_*`, `s3_*`).
  Page version 41. PITFALL: the first seed-11 builds of these two heads read the text before D16 and had other CLB
  and memory counts; they are in `work/archive/seed11_older_text/` (the user moved them with
  `work/clean_seed11.py --go`), no result uses them. `collect.py` stops when the builds of a point do not have one
  source text (`one_text`; the checksum of `<build>/gen/.../attention_o_<shape>.v` without the date of its first
  line). After a change of a kernel file, each build of a head that includes it is stale.
  Parallel builds: plan by the memory against the time, not by the sum of the peaks
  (`dsp_study/scripts/mem_plan.py`, profiles in `scripts/mem_profiles.json`). A build holds 2 GiB or less in ABC, the long part,
  and its peak only in VPR at its end: DSP-only d_model 768 = 61.7 GiB for about 2 h of 8.3 to 9.5 h (ABC 7.3 h);
  DPE-based 512x128 = 9.8 GiB in the last 0.5 h of 6.4 to 7.3 h; DPE-based 128x64 = 5.0 GiB, 3 h; DSP-only d_model
  128 / 192 = 14.1 / 19.2 GiB, 0.9 / 1.4 h. Keep the high parts of two DSP-only d_model 768 builds apart.
  DSP-only Fmax: 124.0 / 101.6 / 60.7 MHz at d_model 128 / 192 / 768 (the 72.2 MHz of the older text is not of this
  design); seed spread 2.0 to 15.9 % of the mean, 27.1 % at DSP-only d_model 192.
  ADP ratio to DSP-only, n = 128 to 2048: Hybrid 0.025 to 0.31; DPE-based 0.13 to 0.30 at d_model 768, 0.70 to 1.43
  (128x64) and 1.33 to 1.60 (512x128) at d_model 192, 1.14 to 2.65 at d_model 128.
  **2026-11-17 evening, D21 (decided by the user, the plan of exp.md section 8; stage 1 waits):** crossbars 64x64,128x64,256x64,
  512x64 (R sweep) + 512x128,512x256 (C sweep); DSP-only and Hybrid at each d_model; DPE-based builds only at d_model
  128 and 768 at the new crossbars (+384 at 128x64 as a check), the other 21 DPE-based pairs estimated (its tiles,
  cycles, Fmax are flat in d_model): 42 new points, 126 runs; 512x256 DPE-based sets the end (14-18 h est., 18 GiB
  VPR per seed). Breakdown (exp.md section 7; the user's form: ADP ratio = A x D, A = area ratio, D = delay ratio with
  delay = cycles/Fmax; qualitative trend bullets per axis + "which trends come from our modeling"; page data only,
  nothing from DSE stage 1): A falls with d_model (DSP-only lanes, D2), flat in n (D4), rises with crossbar size; D
  rises with n at 128x64, flat at 512x128 (DSP-only keeps 64 query rows, D3), so a crosspoint only at 128x64.
  **2026-11-17 night, projected area (estimate, no VTR):** n is an RTL build parameter (NSEQ; no run-time length), and
  every build is at n = 128 (D4). The V banks of the DSP DIMM widen with the PV copy width (1 at n <= 256, 8 at 2048),
  the Q banks and the DSP-only X/Y buffers deepen: Hybrid +11-19 %, DSP-only +6-12 % tiles at n = 2048, DPE-based 0
  (dual-port block 1024x20 / 2048x10). `dsp_study/scripts/project_area.py` + `tb/test_project_area.py`; page v44 draws the
  FLOPs-share/throughput chart again with the area of ONE build at n = 2048 (the user wants THAT chart style, not ratio
  lines, and not the "build at each n" case); exp.md section 6. DPE-based ratio -6..-11 %.
  **2026-11-17 night, D22 (the user):** a build at each n (270 new points, 810 VPR runs, 3-5 days) was "impossible";
  the next sweep builds each point ONCE at n = 2048 (status.py BUILD_NS), its tiles and Fmax at each n, cycles from the
  models with a run-time length register ASSUMED (no RTL change): 57 points, all new (the 15 n = 128 builds stay as the
  record), step 2 = trial of 3 builds at n = 2048. D23 (2026-11-18, the user): the DPE-based head also at each d_model
  (no estimates): 78 points, 78 syntheses + 234 VPR runs (156 reuse a netlist), est. 2-3 days on 64 cores / 107 GiB.
  **2026-11-18 exp.md revision 37 = the plan ONLY** (the user: "just record the experiment plan, assume a fresh
  start"): question, heads, sweep, method, time, steps, risks, files, rules D1-D23 kept by number (code cites them; the
  RTL comment "exp.md section 9" = the rules); results at n = 128, breakdown, projected area: work/archive/exp_rev36.
  **2026-11-18 driver (the user's layout):** `dsp_study/scripts/build.py` (list | run IMPL DM [RxC] | launch --jobs N |
  smoke): builds in parallel, seeds IN ORDER 11 -> 13 -> 17, each seed looks for <build>/cache (key = top text + arch
  checksum) and then runs VPR only (`run_vtr_flow.py -starting_stage vpr` on the cached .blif); folders
  work/vtr_run/<impl>/<d_model>/<RxC>/<seed>/ (DSP-only: dsp/<d_model>/<seed>/), layout in status.py build_dir/seed_dir.
  Smoke passed (small circuit: seed 11 full flow 14 s, seeds 13/17 VPR only from the cache). Clean of the n = 128 builds:
  `dsp_study/work/clean_fresh_start.py` (dry run; the user runs --go; 80 GiB; keeps the DPE cycle records and the page
  CSVs). mem_plan.py reads its profiles from scripts/mem_profiles.json.
  **2026-11-18 D19 in mapping.py:** `bkv_dsp(Q)` = 16 where 16 % Q == 0, else Q (32 at C = 256) for the DSP DIMM and
  DSP softmax (Hybrid, DSP-only); the DPE-based head keeps 16; core_pcw/core_sizes/core_guard use it. DPE-based at
  512x256 maps now. Hybrid at 512x256 STILL STOPS: T = 256 and attn_core's OF_DEPTH = 256 < 2 T (the heads pass no
  depth). FIXED the same day on the user's word (option a): hybrid/attention.v passes .OF_DEPTH(OFD), OFD = max(256,
  2 S BKV / Q); mapping.core_sizes has OFD; all 78 points map. Not yet elaborated (no Yosys run asked): the first Hybrid
  512x256 build checks it.
  **2026-11-18 driver v2 (the user: no memory scheduler; start the largest builds first and watch the memory):**
  build.py units = synth/ (elab + Parmys + ABC, `-ending_stage abc`; <stem>.abc.blif is byte-equal to pre-vpr.blif) then
  seeds 11, 13, 17 VPR-only from cache/; resume = the same command (a unit with a record is skipped; a folder with no
  record is renamed <name>.killed-<time> and run again; a signal-ended flow gets no record and stops the build, NO
  auto retry; a real failure keeps its record); lock per build; `launch` starts each build in its own session;
  `build.py mem` = live memory per build. Kill test on the tiny circuit passed (kill in synthesis, stale seed folder,
  second process exit 2).
  **2026-11-18 two driver defects found in the first real DSP-only runs and fixed:** (1) build.py did not pass
  `--target_utilization 0.11` to VPR for the DSP-only head (D15): DSP-only 128 could not place (3 seeds), 192 routed
  on the wrong device; now status.VPR_ARGS, stored in each seed record; a record of other VPR options or of an older
  text is renamed <seed>.older-<time> and built again. (2) VTR runs VPR under `time`, so a killed VPR gives return
  code 128 + signal (137, 143), not a negative code: killed() now takes codes < 0 or > 128.
  First results at n = 2048: Hybrid builds 22 min (C = 64) to 70 min (512x256), VPR peak 2.9 / 5.4 / 9.1 GiB;
  Hybrid 768_512x128 seed 13 does not route (9 overused nodes; seeds 11, 17 ok) = the user's decision.
  **2026-11-18 DSP-only d_model 576 is outside dsp_attention_o's domain** (its output projection = 1 or 3 instances of
  NI columns, NI a power of two: d_model must be 2^k or 3 x 2^k; 576 = 9 x 64). The elaboration stopped it in 2 s
  (record in dsp/576/synth). mapping.dsp_o_guard now mirrors the guard. Hybrid and DPE-based 576 are fine. Open
  decision for the user (no reference for the 576 ratios). DSP-only 768 seed 11 at n = 2048 with util 0.11: 55,955
  tiles (projected 56,155), 64.2 MHz, VPR 62.3 GiB, 117 min.
  **2026-11-18 afternoon, the user's decisions:** (1) D25: dsp_attention_o splits the output projection into
  d_model/NI instances, NI = DM & (~DM + 1) (largest power of two dividing d_model): same split at 128..768, 9 x 64 at
  576; it changes the DSP-only top text, so all DSP-only points re-synthesize. (2) D24: Hybrid 768_512x128 Fmax = mean
  of seeds 11, 17 if seed 13 fails again (status.ACCEPTED). (3) D15 REPLACED: one rule on every head, the busiest block
  type (incl. pads) at most 90 % used (the user rejected both "auto size" and "equal overall utilization 0.11": at auto
  the DPE-based head was at 0.84 device utilization, CLB 100 %, vs 0.15-0.29 for the DSP-based heads). build.py sizing:
  `vpr --pack` at auto (no chan width = no RR graph; 3-15 min) -> target = U x 0.9 / M (U = VPR's device utilization =
  sum(used x w h / capacity) / (W H), io capacity 8; matches VPR's print on 4 logs), checked by a pack at the target.
  Every finished seed record lacks the rule -> renamed <seed>.older-* and rerun. guard_old.py (work/tmp/builds) stops
  the 7 DPE-based builds that run the old code when their synthesis ends and restarts them with the new code.
  **2026-11-18 15:15 queue (the user: "a list of finished, killed, un-launched work; launch killed or unlaunched work
  when work finishes"):** `build.py queue --jobs 30 --min-free 25` (pid 2633682) replaces the 7 launchers; record
  work/vtr_run/queue.txt, log queue.log; killed first, then unlaunched largest first; failed builds wait for the user.
  Another user (rsunketa) ran waves of ~130 Vivado jobs (88 GiB) at 13:45 and 14:45: the kernel killed 5 of our VPR
  runs (code 137); all resumed. 15:37: the queue restarted a killed DSP-only 256 VPR (18 GiB) at once into the same
  wave -> added --backoff 30 (a killed build waits 30 min) and --min-free 35; queue pid 2745678.
  **2026-11-19 00:20 memory gate (exp.md D26, the user's pick):** 18:40-23:33 our OWN builds killed DSP-only seeds 7
  times (DPE builds left ABC together; DSP 576 + 768 VPR do not fit together). VPR peak ~1.3e-4 GiB per grid cell (DSP,
  Hybrid), 1.9e-4 (DPE); DSP 768 at 681x681 ~70 GiB. build.py wait_for_memory before each seed (first come, first
  served, gate.lock); tests tb/test_build_gate.py. A running process keeps the code it loaded: guard_old.py moves
  old-code builds at the end of their synthesis (second guard for 128/192/256_512x256 and 128/192/256_64x64).
  DPE-based 576_512x128 seed 17 unroutable (60 overused nodes; seeds 11/13 ok, 99.1/90.9 MHz): decided as D27 (below).
  DSE stage 1 shares no DSP-study point now (its heads are at n <= 256).
  **2026-11-20 02:14 the sweep at n = 2048 ENDED:** 78 points, 232 valid seeds + 2 accepted failures (status.ACCEPTED:
  D24 Hybrid 768_512x128 seed 13, Fmax = mean of 11/17; D27 DPE-based 576_512x128 seed 17). D27 CHANGED on
  2026-11-20 (the user): that point = mean of seeds 11, 13 and the EXTRA seed 19 (`build.py run --seeds 19`,
  103.4 MHz) = 97.8 MHz; `status.IN_MEAN` names it, collect.merge takes it only with a valid record of the same
  key, rule and vpr_args (else SystemExit). Pipeline (`dsp_study/results/README.md`): collect.py -> head_sweep.py
  (`--csv`) -> time_split.py -> page.py -> tb/test_head_sweep.py (31) + tb/test_page.py (24) -> render_page.py, light
  and dark -> publish artifact B7NRWjkF4TYCG8gq9gKWvw (version 56). Results: `dsp_study/exp.md` section 10.
  **2026-11-20 D28 (the user): the TURNING POINT IS OUT ("not useful"); the measure is the GAIN over the DSP-only
  baseline = DSP ADP / head ADP (higher is better) = area part (DSP tiles / tiles) x time part (DSP µs / µs), for
  BOTH the DPE-based and the Hybrid head.** head_sweep columns gain, gain_lo, gain_hi, area_gain, time_gain (no
  adp_vs_dsp, no turning()). Page: chart 1 = win map (a row per crossbar, a map per head, cell = gain at d_model x n,
  colour of the head that is better, full at 16x). D30 (chart 3 = compute density vs log(n / d_model), all
  d_model in one panel, page version 49) was REVERTED by D31 (the user, 2026-11-20: "too much overlapping", the
  aggregate view of all d_model "a bad idea", keep the y axes): chart 3 = the version-48 chart again (a panel per
  d_model, FLOPs share left axis, throughput per area right axis, log), page version 50; page.py and tb/test_page.py
  rebuilt from the session's reads of the version-48 files (same 968,130 bytes, 905 marks). The compute density
  (MFLOP/s per tile, head_sweep.density; columns dimm_share + mflop_s_tile) stays in the CSV. Findings: n
  sets the cycles (<= 0.4 % change over d_model; DSP-only 5.3 %), d_model sets tiles/Fmax; at C = 64 the DIMM share
  explains 96 % (DPE) / 91-93 % (Hybrid) of log density (one curve), DSP-only density is set by d_model (85 %);
  512x256 does not collapse (DPE cycles x54 over n vs x164 at 128x64). D29 (the user, 2026-11-20):
  no R/C sweep chart ("R and C do not have much impact, d_model is the most important"); chart 2 = per crossbar
  (a) gain vs d_model (log-log), band over n + lines n=128 dashed / 2048 solid, ring at the DPE break-even; (b)
  break-even map n vs d_model (regions DPE better / DSP-only better, seed band, the six models as lines).
  `head_sweep.break_even` (log-gain interpolation; "below"/"never"/None). Variance of log2 gain: d_model 81 % DPE /
  90 % Hybrid, crossbar 11 / 4 %, n 4 / 1 %. Break-even d_model (C = 64): ~130-145 at n=128 -> 245-265 at n=2048,
  flat above n=1024; 512x128 ~240-266; 512x256 ~294-362. The 93-word paper paragraph is in exp.md section 10
  (section 10 also has the chart-3 variance table). PITFALL fixed: page.decades put 1000.0000000000001 outside 10^3 (log10 rounds onto 3.0).
  External skill pages: github.com fetches gave HTTP 503; raw.githubusercontent.com with curl works.
  Findings: gain rises with d_model for both heads (area part: DSP-only tiles x4.1); R changes the gain by <= 19 %
  (seed range 22 %: no rank); C trades area for time and pays only at long n (best Hybrid crossbar 512x128 at
  n >= 512); DPE-based best 128x64 everywhere; DPE-based gain 0.25-7.94 (>= 1 at each point from d_model 384),
  Hybrid 1.70-33.1 (3.9-10x the DPE-based gain). OPEN: R5 (DSP-only Fmax 88.7 -> 50.5 MHz from d_model 256 to 384,
  cause not known; it makes the time part peak at 384); `scripts/flops_share.py`, `scripts/project_area.py` and
  their tests (n = 128, they read the old ratio columns) to update or retire; a delete script for
  `results/attention_o_n128.csv`, `results/turning_points.csv`, `results/flops_share.*` and the `*.killed-*` folders
  (the user runs `--go`).
  **2026-11-17 NEXT PLAN (exp.md D18-D20):** DSP study at d_model {128,192,256,384,576,768} x crossbar
  {128x64,256x64,512x64 (R sweep), 512x128,512x256 (C sweep)} (66 points, 3 seeds); Hybrid B_kv = 32 at C = 256
  only, DPE-based B_kv = 16 everywhere (D19, not in mapping.py yet: today the DSP rule stops the whole head at
  C = 256). DSE stage 1 RERUNS with the head of `dsp_study/dpe/` WITH the output projection (54 attention + 36 FC;
  `rtl/` untouched; templates to be copied to `dse/stage1/rtl/`, a new driver). One synthesis per point, kept as a
  cache, VPR per seed: the netlist after ABC is identical for seeds 11/13/17 (checked at 6 points, comment lines
  apart); the DSE arch and our arch differ only in the `wc` startx (6 vs 14), so a netlist serves both FPGAs.
  State: `python3 dsp_study/status.py [-v] [--seeds]` and `python3 dse/stage1/status.py [-v]` (read only; the
  default is a short summary, the user's wish of 2026-11-17: runs required, done, caches; `-v` the details). The first stage
  1's run folders are NOT in this repo (main's leftovers folder, outside; the user stopped my read of it on
  2026-11-17, so keep audits inside the repo unless asked). The tools of the old scratch folder
  `dsp_study/work/tmp/builds/` that are still in use (render_page.py, mem_plan.py, overuse.py) are in `scripts/` since
  2026-11-21; the others went out with work/tmp.
  Clean scripts (dry run by default, the user runs `--go`): `work/clean_stale.py`, `work/clean_runs.py`,
  `work/clean_hybrid_old.py`. `clean_stale.py --groups all` also removes `work/tmp/<folder>` scratch: keep evidence
  that must last in `exp.md` or in a test, not in `work/tmp/`.
- dsp_study build facts (measured): the memory peak is in VPR, at the end of a build (Hybrid 2.7 to 7.1 GiB,
  DPE-based 13.7 to 19.2 on the earlier builds; DSP-only d_model 768: 58.6 GiB on 695x695, 8 h 24 min, of which
  synthesis about 6 h 38 min); a DPE-based build takes 3 h at 128x64 and 7 h at 512x128; a failed attempt in `vtr.build` starts again from synthesis; a build that VPR cannot
  route still reports an Fmax (use it only if the flow passed); other target utilizations never made an unroutable
  build routable. The FPGA's memory block is 20 Kb (1024x20 dual port). `no_folded_reset` is our check on
  `parmys.out` (clamps that Parmys folds into constant registers), not a VTR failure.
- dsp_study, the Hybrid head before 2026-11-16 at 512x128, d_model 768: not routable with eight seeds (overused
  vertical wires at the six crossbars with 513 input nets; each `dpe_proj` had its own input transposer, so the Q, K
  and V crossbars got three copies of the token bits; the DPE-based head shares the nets and routes). The head of
  2026-11-16 shares them too and routes with seed 11 (it also has fewer crossbars and CLBs: no single cause is
  isolated). Tool: `dsp_study/scripts/overuse.py <VPR run folder>`.
- 2026-11-21 **dsp_study is in git** (the user: "keep the VTR run files and delete the archive/ stuff; the others get
  tracked"): commits 0854735 (83 files, 3.7 MB) and c9bbef8 (overuse.py), on nifa++, pushed 2026-11-21 (origin/nifa++ = c9bbef8); the user ran the clean (--go). work/ stays
  untracked: keep work/vtr_run (all builds, 410 GiB, the user's call) and work/runs (head_sweep.py reads its DPE cycle
  records). `dsp_study/work/clean_2026-11-21.py` (dry run; the user runs `--go`) deletes the stale n = 128 / D28 files
  (flops_share.py, project_area.py, their tests, attention_o_n128.csv, turning_points.csv, flops_share.png), the
  caches, work/archive/, work/tmp (made again empty), work/gen and the old clean scripts. After it, the docs name no
  file in work/archive.
- 2026-11-22 **dsp_study charts 4, 5, 6 (D32, the user: "build the chart 4 5 6 just after" chart 3; plain short text,
  self-explained axes)**, page version 51 (1.98 MB), NOT committed. Chart 4: gain of DPE-based = step 1 (DSP-only ->
  Hybrid R x 64: projections on crossbars, 2.67-33.1) x step 2 (Hybrid R x 64 -> R x C: wider DSP core, 0.34-0.75 at
  n=128, 1.06-1.44 at 2048) x step 3 (Hybrid -> DPE-based, same S and Q: core on crossbars, 0.10-0.26 at ALL 180
  points), exact (`head_sweep.steps`). Chart 5: core speed n^2/core at n=2048, identical at each d_model: DPE 5.69 /
  10.92 / 21.81 at C = 64/128/256, Hybrid 7.54 / 15.30 / 29.28, DSP-only 7.58 (a crossbar job is 180-187 cycles at
  each C). Chart 6: fill / core / drain in µs, a CSS radio choice of d_model. `scripts/time_split.py` -> 
  `results/time_split.csv` (legacy simulator for the DPE fill, 114 s with 12 processes; it checks each row against
  the sweep and the record's head_cycles). Chart 5 is along C, so D29 does not apply to it (the user asked). Step
  colours: green #008300/#0ca30c and magenta #e87ba4/#d55181 with the DPE blue pass the validator on all pairs;
  violet beside the DPE blue FAILS. Tests: test_head_sweep 27, test_page 22.
  **LATER 2026-11-22, D33 (user), page v52:** chart 5 = THROUGHPUT DENSITY of the attention core, GOPS per 1,000
  tiles ("scores per clock cycle" is not a standard term; "consider both area and delay"); core area = an ESTIMATE,
  the least-squares line of head tiles over the six d_model builds at d_model = 0 (`head_sweep.core`), Fmax of the
  d_model 128 build: DPE core 5.9-7.6, Hybrid 41-57, DSP-only 43 (= Hybrid C = 64, a self-check). Core-only builds
  (9 builds, 27 VPR runs) were offered, not asked for. Chart 4: "move to" was unclear to the user; a table of the
  four heads (projections / DIMMs / softmax / tiling S, Q) marks the ONE unit that differs per step. Not committed.
  **2026-11-23, D34 (user), page v53:** the user REJECTED the fitted core area ("too noisy") and the fill/core/drain
  boundaries ("not that precise") for any unit split, and wants NO new builds. Evidence from what exists = two pairs
  of built heads that differ in one unit: PROJECTION effect = Hybrid R x 64 over DSP-only (2.67-33.1), CORE effect =
  DPE-based R x C over Hybrid R x 64 (0.05-0.26, below 1 at all 180 points); each = area x cycles x clock exactly;
  gain = P x C exactly (`head_sweep.effects`, `pair`). Projections win by AREA (DSP projections +8.6k to +50.7k tiles)
  and CLOCK (DSP-only 51-89 MHz at d_model >= 256), not cycles (x1.06 at n=2048); the crossbar core is +15.6k tiles
  at 128x64 at each d_model, almost all CLBs. Chart 4 = diverging log bars P and C (green area, magenta cycles,
  hatched clock), gain line; chart 6 DELETED; chart 5 y = "Throughput density (GOPS per 1k tiles)" (still the D33
  estimate). `head_sweep.steps` removed. Not committed.
  **LATER 2026-11-23, D35 (user), page v54:** the stacked log bars of D34 were "very weird and not intuitive";
  chart 4 = TWO LINES per panel: projection win P (green, up triangles) and core loss 1/C (magenta, down
  triangles), log axis, the region where win > loss shaded DPE blue; gain = win / loss; area/cycles/Fmax split only
  in tooltips and the table. Say "Fmax", not "clock". At 128x64, n=2048 the core loss is flat ~x5 and the win
  rises x2.7 -> x18: crossing between d_model 192 and 256.
  **LATER 2026-11-23, D36 (user), page v55:** "we just say normalized ADP on the y-axis. and we are comparing the
  DPE-based vs DSP-based, not hybrid": chart 4 = NORMALIZED ADP (DSP-based = 1, lower is better, log), three lines:
  projections on crossbars (1/P, green, below 1), attention core on crossbars (1/C, magenta, above 1), DPE-based
  head = product = 1/gain (blue), region below 1 shaded. Legend/tooltips never say Hybrid; only Definitions say
  the split uses the Hybrid builds.
  **LATER 2026-11-23, D37 (user), page v56:** the D36 labels did not say how the y value is calculated. Charts 4
  and 5 ONLY name the heads DPE-based, Hybrid-based, DSP-based (charts 1-3, kernel charts, tables keep DSP-only /
  Hybrid; data keys unchanged; `page.NAME45`). Chart 4: y "Normalized ADP (DSP-based = 1, log)"; legend = short
  name + formula: Projections ADP(Hybrid-based R×64) ÷ ADP(DSP-based), Attention core ADP(DPE-based R×C) ÷
  ADP(Hybrid-based R×64), DPE-based ADP(DPE-based R×C) ÷ ADP(DSP-based); "ADP = tiles × cycles ÷ Fmax"; tooltip
  has the formula with the row's crossbars and "ratios: tiles × cycles ÷ Fmax".
  **2026-11-29 D48 (user: the chart 4 legend is "too weird, too much, too confusing"), page v57:** a table of the
  three heads above chart 4 (projections on DSPs / crossbars; core DSP DIMMs + table softmax / crossbar DIMMs + ACAM
  softmax; crossbar none / R×64 / R×C); legend = "Projections: Hybrid-based ÷ DSP-based", "Attention core: DPE-based ÷
  Hybrid-based", "DPE-based: DPE-based ÷ DSP-based = projections × attention core", no ADP(...) or crossbars (those
  stay in the tooltip). Lesson: a formula legend needs the definition of each head next to it. Page v58: line names
  "Projections to crossbars", "Attention core to crossbars", "Both (DPE-based)" (the user read "Projections" as the
  projections alone; every value is of WHOLE heads, the Hybrid head is the middle step, so blue = green × pink).
  **2026-12-03 D50, page v59:** chart 3 has a second figure, Hybrid ÷ DSP-only and Hybrid ÷ DPE-based on a LINEAR axis
  (layout of chart 3, `page.chart_ratio`, test `t_each_ratio_has_its_mark_on_a_linear_axis`). Why Hybrid ÷ DPE-based is
  ~constant (user asked): tiles = core + c·d_model, core fit (128x64) Hybrid 4,913 + 0.47/d_model, DPE 20,568 + 0.35,
  DSP-only 5,076 + 66; so tiles ratio ≈ 4.2 at every d_model; cycles ratio 1.06 (n 128) -> 1.33 (n 2048), Fmax ~0.95:
  4.2 × 1.06..1.33 × 0.95 = 3.9..5.4 (512x256: 6.0 × 1.03..1.33 × 1.08 = 6.8..8.8). Data checked, not an error.
- 2026-11-23 D38 (user): fairness of the EXP unit. `dsp_study/exp_compare.py` (test `tb/test_exp_compare.py`, 8) prints
  MSE vs numpy exp of 100 random int8 (seed 0): DPE-based = ACAM form (oracle `nldpe_ref.acam_transform`), DSP/Hybrid =
  the 256-entry `exp8` table read from `dsp/softmax.v`. Finding: the two units give the SAME byte on all 256 inputs (the
  table is generated from the ACAM form), so the MSE is equal. The softmax CARRY differs: DPE oracle carries l and o in
  the log domain (EXP(LOG) drift, decision A), `dsp_softmax` multiplies alpha x l and alpha x o exactly on DSPs. The size
  of that gap is not measured.
  2026-11-23 `tb/check_nl.py` ALL PASS (32 cases, 0 wrong, iverilog, the user's go): `dpe_nldpe.v` in EXP and LOG mode and
  the CLB table give the bytes of `forms.py` on every int8 input, so RTL ACAM = table = oracle. OPEN: the user wants a
  better exp in the same 256x8 table "if we can", but the best table under the raw-numpy metric is degenerate (0 for x<0,
  255 for x>=6: MSE on x<=0 1.8e4 -> 0.0012) and would break the softmax carry; it would also need a rebuild of the 42
  DSP-only/Hybrid builds. Waiting for the user: whole-softmax comparison first, best table now, or a scaled table.
  2026-11-23 REFRAME (user): DSP-only/Hybrid softmax is not bound by the DPE's 8 bits, so design a better exp/log there.
  Facts read from the RTL: scores into `dsp_softmax` are int8 in BOTH heads (QK dsp_dimm SHIFT 5, OW 0 = sat8(sum>>5),
  the DPE DIMM's NARROW; the DIMM can output raw sums: the PV instance has OW 21); P, l, alpha, o carry, output are 8 bit;
  the arch DSP sop_4 has 9-bit operands. Projections differ: DSP-only sat8(XW >> ceil(log2 DM)), Hybrid trunc8(XW)
  (crossbar REGULAR, wraps). Next (proposed, not started): Python accuracy study vs float attention (DPE oracle, as-built
  DSP/Hybrid, wider regular softmax); needs a score scale (default: real logit = code / 16), the user decides.
  2026-11-23 D39 (user: treat the DPE-based head as the baseline, redesign DSP-only and the Hybrid DIMM + softmax at "full
  precision" under a 32-bit lane, all integer): `dsp_study/precision_bounds.py` (test `tb/test_precision_bounds.py`, 10)
  prints the exact worst-case widths. Projection out = 15 + ceil(log2 d_model) = 23..25 bits. Arch DSP modes: 4 x 9x9
  (sop_4), 2 x 18x19, 1 x 27x27 (+64-bit chain), fp16 x2, fp32 x1. Cap 32: Q,K <= 13 bits (QK^T 32 bits, 18x19), O <= 18
  bits (O x Wo int8), F + wV <= 32 - log2 n, so P has F = 13 fraction bits at n = 2048 with V int8 (17 at n = 128); exp input
  u = 4 integer + K fraction bits in log2 units with K = F - 1 (total P error 1.83 LSB at K = 12; 11.3 at K = 8). Risk
  found: weights below 2^-(F+1) of the max round to 0, up to n 2^-(F+1) = 12.5 % of the max weight at n = 2048, F = 13.
  Proposal only: score scale, F / V-width split and a cap on the accumulators wait for the accuracy study.
  2026-11-24 REVIEW of D39 (scratch integer model `dsp_study/work/tmp/review_d39/check_design.py`, `check_more.py`, logs
  beside them; n 2048, 64 rows, against float64). Wrong in D39: (1) F need not fall with n: keep P at 17 bits (the 18-bit
  port of `int_sop_2`) and round each BLOCK sum of PV by log2 n - 7 bits; o stays 32 bits, l is 28 bits exact, the block
  sum 29 bits. O error, gaussian logits sd 3 nat: 0.55 V LSB max (F 13) -> 0.02..0.05; worst tail 14.2 -> 1.0. (2) K = F - 1
  is too strict: K = 12 gives the same O error as K = 16. (3) The integer-maximum shift carry doubles the tail bound (25 %,
  not 12.5 %) and saves no DSP: the lane DSPs also do the final scale, and a 32-bit barrel shifter per lane costs more than
  a DSP (estimate). Keep the exact maximum and a multiplier carry (o 32 x alpha 18 bits = two 18x19 products per lane).
  (4) The arch `int_sop_2` has ax, bx 18 bits, ay, by 19 bits and a 37-bit result and chain (sop_4: 64). (5) The cut of d
  to 18 bits adds to the exp error (2.2 LSB at F 13, not 1.83); round the cut in the carry path (truncation: +0.07 V LSB
  bias). 2026-11-24, the user's go: `precision_bounds.py` (17 tests) and exp.md D39 (revision 47) now hold this form, with the
  integer model in the script (`exp_unit`, `conv`, `softmax_pv`, `final_scale`; part 6 = its check against float64). The
  final scale saturates O (the cut of l gives one code over at O = -128). K = 14 gives the same O error as K = 12. No
  Verilog changed: the user gives the details of the new RTL design next.
  2026-11-24 FULL-PRECISION RTL STAGE (the user): new folders `dsp_study/dsp/full_precision/` and
  `dsp_study/hybrid/full_precision/`, each with a PLAN.md (the main plan is the dsp one). The user's 5 rules: the same five
  .v files; each module keeps its ports, instances and mapping (lanes, chains, slots, FIFO depths, K/V memories), top pins
  identical; each file is a copy of today's file with only the precision constants and the logic they need changed; each
  edited file gets an iverilog run at the smallest size against a Python reference that prints the expected values; then
  the head simulation at d_model 128, n = 128. Rule 6 (the user, the same day): the driver script that launches the
  simulations and the VTR builds of a head is in that head's `full_precision/` folder (`run.py`, the steps of
  `scripts/run.py`; `ref.py` and the testbenches in `dsp/full_precision/`, run files in `work/full_precision/`).
  Goal: 6 builds against the page (DSP-only d_model 128 and 768; Hybrid
  128x64 and 512x256 at both). The plan waits for approval with 3 decisions: o of 27 bits (one 27x27 DSP per lane, as
  today; model O error 0.041 against 0.029 V LSB) or 32 bits (two DSPs per lane); a VTR smoke of `int_sop_2` and
  `mult_add_int_27x27` first; O of 16 bits at the port of `dsp_attention`.
  STATE 2026-11-24 (late): the user decided o 27 bits, the smoke first, O 16 bits. Steps 1 to 9 of the plan are DONE:
  the five files in each folder, `ref.py` + `tb/` + `run.py` (ref | sim | vtr | table) in dsp/full_precision, `run.py`
  in hybrid/full_precision, `scripts/check_modules.py` with the two folders as a second group, `tb/test_full_precision.py`
  (13 tests). Each kernel, the core and the two heads (d_model 128, n 128) match the integer model bit for bit. The VTR
  smoke of `int_sop_2` + `mult_add_int_27x27` passed (3 DSPs). DSPs: DSP-only 1,313 -> 1,834 and 6,433 -> 8,234;
  Hybrid 289 -> 426 (128x64), 1,089 -> 1,634 (512x256); cycles +0.1 % at n = 2048. The Hybrid head at 512x256 also matches (the user's go).
  BUILDS (the user's go of 2026-11-24: all 6, 24 flow runs; `work/full_precision/vtr_run/`; results in section 10 of
  `dsp_study/dsp/full_precision/PLAN.md`; `python3 dsp_study/dsp/full_precision/run.py table`). 2026-11-25 02:00: 3 valid
  (3 seeds each): DSP-only d_model 128 = 18,158 tiles, 67.8 MHz (today 13,558, 113.3), ADP 2.24x today's; Hybrid
  512x256 = 18,020 / 18,256 tiles, 50.8 / 49.4 MHz (today 12,152 / 12,377, 84.5 / 83.1), ADP 2.47x / 2.48x. Against the
  DPE-based head: DSP-only d_model 128 0.50 -> 1.11 (128x64), Hybrid 512x256 0.114 -> 0.28. Slowest paths = the maximum
  of a word in the softmax (one-cycle tree of SB-bit compares, 18 / 24 LUT levels); next = routing to memory and DSP pins
  (est. 87 MHz DSP-only, 58-63 MHz Hybrid with a register in the tree; no build). Hybrid 128x64 = 6,890 / 7,161 tiles,
  68.2 / 70.6 MHz (today 4,956 / 5,257, 104.8 / 104.6), ADP 2.14x / 2.02x, against the DPE-based head 0.19 -> 0.40 and
  0.21 -> 0.42; these 2 builds are a second run (the first stopped in the sizing step: 426 of 473 DSPs = 90.06 % after 4
  tries; the user's go of 2026-11-25: 8 tries, D15, `scripts/build.py`, test `t_sizing_tries_8_targets`). ALL 6 VALID
  (16:32): DSP-only d_model 768 = 66,530 tiles, 56.7 MHz (today 55,955, 65.3), ADP 1.37x, against the DPE-based head
  3.70 -> 5.06 (128x64) and 2.59 -> 3.55 (512x256); 16.6 h, VPR peak 74.8 GiB; its 100 slowest paths = routing from a
  register to memory pins on the 767x767 device (no LUT), so a register in the max tree does not help that point.
  2026-11-27 ACCURACY FLOW (exp.md D43; D41's placeholder form is REPLACED): `python3 dsp_study/accuracy.py [--n ..]
  [--dm ..]` = 5 wrappers (dpe(w,R,C), dsp_draft(w), dsp_full(w), hybrid_draft(w,R,C), hybrid_full(w,R,C)) ->
  Attention.run(X): real values + quantization points (Adc per projection, ONE Exp table with a 2^k setting per use, ONE
  Log table on 7-bit magnitude codes, Shift = power-of-two step ROUNDED to nearest, RowShift = per-row step for the
  carried l, o); first run calibrates, second gives Y; same 8-bit X and W (q8) for all; SQNR dB per layer (total/alone);
  target = dpe's SQNR of Y. The user's choices: shapes of the study, same input for all heads, random weights now, real
  weights later, no tree training, "same ACAM weights for the same function". Differences from the RTL: rounding (RTL
  floors: below 0 dB at n 2048) and per-row carry shifts (RTL's global >> log2 n zeroes small rows). Result on random
  weights, 15 shapes (122 s, work/logs/accuracy_sweep.log): dsp-draft, dsp-full, hybrid-draft meet dpe at all 45 points,
  hybrid-full below at 28 (O in units of V, 8 bits; O is 5-17 % of V on random data); dpe falls to 8.4-9.3 dB at n 2048
  (log-domain carry of l, o through the one LOG table, ~1 % per block, same sign). Tests: 17 + 12 caught mutations
  (work/tmp/mut/run.py). The full softmax stays bit-exact to ref.core.
  2026-11-27 ACCURACY PAGE (exp.md D44): artifact https://claude.ai/artifact/3ADeJnguq9EQQBFjYcVowg = results/accuracy.html
  from `scripts/accuracy_page.py` (reads work/accuracy/seed_<s>.json of `accuracy.py --seed s --json`; 8 seeds 11..37 run
  as 8 parallel processes, ~2 min); v2 (the user: "too much words", CI not intuitive): only the figure of relative error %
  vs float64 and a table dpe vs dsp-draft vs hybrid-draft; v3 (the user's meaning of "fair"): SIMILAR ACCURACY = largest /
  smallest of the three mean errors <= limit (2x default = one bit; the reader sets it on the page); only then compare ADP.
  At 128x64: similar at 10 of 15 shapes (all n <= 512; n 1024 borderline 1.94-2.05x; n 2048 ~4.1x, dpe 34-38 % vs drafts
  8-9 %). One synthesis at N = 2048 does not change accuracy (full softmax: <= 1 LSB of O; FIFO depths hold values).
  2026-11-28 REAL WEIGHTS (exp.md D45, the user's choices: real X, native lengths, plain attention, layer 0 head 0, no bias):
  env dsp_study/.env/ (torch 2.15 cpu, transformers 5.24, datasets 5.2; 1.5 GB), data dsp_study/model_utils/ (hf/ cache
  1.3 GB, heads/<model>_n<n>.npz 223 MB), both git-ignored. `.env/bin/python -I scripts/real_heads.py` records X (hook on
  the query projection, models loaded with dtype=float32: SmolLM is stored in bfloat16) and head-0 weights of BERT-Tiny
  (128), DeiT-T (192, n 197), BERT-Mini (256), DeiT-S (384), SmolLM-135M (576, n to 2048; MobileLLM is gated), BERT-base
  (768); text = WikiText-2 test, images = clane9/imagenet-100 (Imagenette needs a loader script). transformers 5 names
  the ViT projections layers.0.attention.q_proj (found by name suffix). `accuracy.py --heads FILE --json OUT` (16 files in
  parallel, ~10 min; SmolLM n 2048 is the slow one); FullSoftmax pads n to a power of two with masked keys. Page v4 = these
  results (panel per model, own y scale). Result at 128x64: dpe / dsp-draft / hybrid-draft within 1.04-1.78x at 15 of 16
  shapes (errors 3.3-11 %), SmolLM n 2048: dpe 50 % vs 13 %; SmolLM errors >= 8.6 % for all (X outliers: max = 18.8 std).
  The "similar accuracy" limit (2x default on the page) is still the user's open choice.
  Same day, later (the user): n to 2048 for every model (BERT/DeiT above 512/197: X joins the inputs of consecutive windows
  or images, cut to n; npz stores `native`; the page does NOT mark them: the user, 2026-11-29), crossbars 128x64 and 512x256 only
  (accuracy.py SIZES; page = one panel group per crossbar). Ratio <= 2 at 27 of 28 shapes at 128x64, 21 of 28 at 512x256
  (hybrid-draft better there: B_kv 32); draft errors also grow with n (their 7/8-bit carry per block).
  2026-11-29 (exp.md D46, the user): page = ADDED error sqrt(e^2 - floor^2) per run (floor = float64 head on the 8-bit X
  and W; `accuracy.py floor()`), INT8 yardstick (`int8_head()`: every tensor q8, P unsigned step max/255, float softmax;
  `accuracy.py --heads F --base --json` = floor + INT8 records only, 7 s for 28 files), columns floor | INT8 | 5 designs |
  "error precision bits" (log2 largest/smallest added error of dpe, dsp-draft, hybrid-draft; limit 1 bit) | bits above
  INT8. FINDING: the INT8 yardstick's own added error explodes with n in BERT-Tiny / BERT-Mini / DeiT-S (one P step per
  tensor zeroes small P), so it is a fair yardstick only at short n. THE USER REMOVED THE YARDSTICK (same day; code,
  page and tests have the floor and the added error only). THE FLOOR = 8-bit X, W in AND 8-bit Y out, nothing rounded
  inside (the user: every design reads and writes 8 bits; `accuracy.floor()` = q8(truth(q8 X, q8 W)["Y"])); added error
  = sqrt(e^2 - floor^2); added <= floor <=> at most 0.5 bit lost ("at the 8-bit limit"). At 128x64 dsp-full is at the
  limit at 24 of 28 shapes; the drafts and dpe mostly only at short n.
  2026-11-29 PARETO (exp.md D47): the user rejected the floor as an "equivalence margin" (not standard; error is
  continuous, larger is always worse; the task effect is a cliff, not levels). Page v12 adds "Cost against accuracy
  (Pareto)": per model and crossbar, x = ADP / ADP of dpe (results/attention_sweep.csv, draft heads), y = added error /
  dpe; lower left = dominates dpe. Result: hybrid-draft dominates dpe at 25 of 26 shapes (128x64; the other is equal error)
  and 26 of 26 (512x256); dsp-draft dominates at 6 / 12, trade-off at 19 / 13 (dpe cheaper but less accurate, mostly
  d_model >= 256), dpe dominates it at 1 (BERT-base n 128). Open: the trade-offs need the error the task accepts
  (a noise-sensitivity sweep on a float model was offered). Page v13 (the user: lines of all n in one panel are too
  crowded): buttons for n above the panels (first n = 512), one panel per model shows dpe (circle, always (1, 1)),
  dsp-draft (square), hybrid-draft (diamond) at that n; dpe's added error and ADP under each title; counts at the
  selected n and at all n. Across the full front, hybrid-draft is alone on the front at 49 of 52 shapes.
  2026-11-29 PRECISION TABLE (exp.md D49), accuracy page v15, first section. The user found the 16-row form "too
  detailed": now 5 rows (projections, QK^T, softmax, PV, output projection), each cell input bits -> output bits, the
  float64 reference in the first column, the floor (D46) in the second (page v16; 8 -> float64, float64 inside,
  float64 -> 8; the test checks acc.floor reads only 8-bit X and W and writes an 8-bit Y one rounding from truth). `accuracy_page.precision()` from ref.py constants; the test
  `t_precision_matches_the_models` checks each cell against the model objects of accuracy.py and the stage chain (10 of 10
  wrong cells caught). Values: dsp-full 8 -> 13 (Q, K), 8 (V); 13 -> 32; 32 -> 17; 17 (P), 8 (V) -> 16; 16 -> 8.
  hybrid-full 8 -> 8; 8 -> 22; 22 -> 17; 17 (P), 8 (V) -> 8; 8 -> 8. dpe and drafts 8 -> 8 everywhere (dpe gives log P).
  Pitfall: headless Chrome has a 500 px minimum window, so a 400 px screenshot looks cut; measure scrollWidth instead.
  2026-11-25 ACAM DECISION TREES (exp.md D42; the user's files dsp_study/params.txt + bert.encoder.layer.0.attention.self.
  matmul1.acam_exp.zip, BERT-Large on SQuAD): params.txt line = layer, function, scale s, zero point z (REAL, not an
  integer), min and max of the OUTPUT from PTQ calibration (s = (max - min)/255, z = -min/s), bits, code range pos = 0..255
  (y = s (q - z)); the zip has dt_bit_k.npy = (rows, 2) float intervals (lo, hi) OPEN of the real input x where bit k is 1
  (nan = no limit, one ACAM row each), and the bits are a GRAY CODE (bit 0 64 rows ... bit 7 1 row, 128 rows); train_data.txt
  = 5000 x evenly spaced over f^-1(output range), code floor(f(x)/s + z + 0.5) in float32, string MSB first; fully grown
  sklearn trees (thresholds = midpoints). REFERENCE CODE: github HewlettPackard/nl-dpe TCAD (commit 4796f84; shallow sparse
  clone in dsp_study/work/ext_nl_dpe/repo): tree/tree.py trains, models/utils/fuse.py class ACAM = the ACAM model (float in,
  lo < x < hi, OR of rows, Gray decode, y = s(q - z)), AnalogMatmul = log1(|a|) + log2(|b|) -> exp per product, sign, exact
  float sum; AnalogSoftmax = exp1(x - max) -> sum -> log -> exp2(x - max - log sum) (whole row); Linear = float GEMM + an
  identity ACAM as the ADC. Load with np.load(allow_pickle=False). `python3 dsp_study/acam_dt.py`: within 1 LSB of the ideal
  code, largest error 0.90 LSB (ideal 0.50), RMS equal. No sklearn / torch on this machine. Not in the oracle / sim / RTL
  yet (needs the user's go).
  Pitfalls: a driver named run.py beside scripts/run.py (import scripts/build.py only with scripts/ first in sys.path);
  the exp scale follows the score width (c 36933, sh = max(0, SB - 21), E = min(17, SB - 4)), so a core test at d != 64
  needs the reference with SB = 2 QB + log2 d.
- 2026-11-16 pitfall: Yosys accepts a part select that is out of range (`t[LW-1:0]` at `LW = 0`) with a warning and
  sets the bit to undef; iverilog rejects it. `dsp_softmax` had six such selects at one word for each row of scores
  (the core at 512x128), so the old Hybrid 512x128 builds had undef logic and no simulation at that size. Before a
  build at a new size: compile with iverilog (elaboration only), and grep `elab.log` for "out of bounds".
