# Ledger

The one ledger of the project: status, decisions, open items. Run files and logs go in `work/` (gitignored). The log of
the work up to 2026-11-03, and the "Needs you" items it closed, are on `main` (`main:v3/LEDGER.md`); this file starts
with the branch `nifa++`.

## Status

- **2026-11-29, the ATLAS example in one folder; the cores named by their shape.** On your word ("a standalone
  self-contained folder ... the generated catapult C++, config files, our reusable IP files and final generated RTL";
  then "lets just use the name: gemm_{rows}x{cols}_{k}_{n}.v and no more fc1 fc2 and fc3"; "reorg the folder
  mlp_flow/ to be more clean"). Decisions in Decisions.
  - **The cores.** gemm-ip-gen writes one core module for each GEMM shape, `gemm_<R>x<C>_<K>_<N>`, in
    `gemm_pkg/rtl_sim/` and `rtl_vtr/`. Each instance gets `M`, `MODE` and `WSET` through `ac_blackbox().parameter()`
    (Catapult accepts integer parameters, `ac_blackbox.h`). `WSET` is the GEMM's index in the model (a knob that
    `normalize_config` sets); the simulation core reads `weights/w<WSET>_<v>_<h>.hex`. The design doc §2.3, §3 and
    §5 say so. Tests: `test_rtl` 13 of 16 here (the 3 others need yosys), with 3 new tests (two weight sets and both
    modes on one module; bad parameters stop the simulation; a model with two GEMMs of one shape gets one core file
    and each instance equals the simulator); `test_csim` 13 of 13 (WSET in model order); `test_passes` 14,
    `test_graph_check` 9 (`work/atlas/names/`).
  - **The folder** `atlas/example/nldpe/mlp_flow/`: `input/` (`config.yml`, `model.keras`, `tb_input.npy`,
    `tb_output.npy`), `run.sh`/`run.py`, `out/` (ignored), `output/` (in git): `hls/` (the HLS C++ and the GEMM
    headers), `rtl/myproject_sim.v` and `rtl/myproject_vtr.v` (each the complete design in one file: Catapult's RTL,
    the cores, `gemm_top` and `dpe` from `rtl/sim` or `rtl/vtr`), `rtl/weights/`, `summary.txt`. Without Catapult
    a run leaves `output/` unchanged. You removed the old layout (`config/`, `ip/`, `view/`) with
    `work/atlas/mlp_flow/clean_old_layout.py --go`.
  - **The headers** (your word: "change the header names"). A GEMM's C++ header, class and stream entry are
    `gemm_<R>x<C>_<K>_<N>_w<WSET>` (`.h`, `_ccore`, `_stream_const_weights`), at the package root; the manifest maps
    each layer to its `header` and `ccore`. No file name holds a layer name now. Catapult's own stage modules in
    `rtl.v` (`gemm_fc1_stage`, ...) keep hls4ml's layer names. `run.py` lists each file of the run with its folder;
    without Catapult it prints `[ERROR] No Catapult backend found on this machine`, lists the files in
    `out/project/` and exits 1 (run with `MGC_HOME=/nonexistent`: `output/` unchanged). Catapult run
    (`work/atlas/hdr/run_catapult.log`): the same checks pass (csim 0 of 80, SCVerify 8 frames 0 errors, latency 71,
    interval 26); both single files compile alone. Tests: `test_csim` 14 of 14 (new: the header names, the dispatch
    and `verify`), `test_rtl` 13 of 16 (the 3 others need yosys), `test_passes` 14, `test_graph_check` 9
    (`work/atlas/hdr/`). You removed the 3 old headers in `output/hls/` with
    `work/atlas/mlp_flow/clean_old_headers.py --go`.
  - **For the other machine.** `run.py` writes the folder's paths in `output/` relative to the folder (no local path;
    run `work/atlas/hdr/run_portable.log`, the same checks pass). Committed: gemm-ip-gen `bf96819`, atlas `fab9d3a`.
    VTR of `output/rtl/myproject_vtr.v` (one root module, `myproject`; `gemm_top` and `dpe_blackbox` equal to
    `rtl/vtr/`) is not run yet: a copy under `work/`, `dse/vtr/run_vtr.py`, arch `nl_dpe_128x64_auto.xml`, and the
    gate of 6 `dpe` blocks in VPR.
  - **The run** (`work/atlas/mlp_flow/run4.log`, `output/summary.txt`): 3 core modules, one for each shape, with
    `#(M, MODE, WSET)` = (1, 1, 0), (1, 0, 1), (1, 0, 2) in Catapult's `rtl.v`; the 4 IP copies equal to `rtl/` byte for
    byte; csim 0 of 80 outputs differ from the oracle; SCVerify 8 frames, 0 errors; latency 71 cycles, interval 26 at
    3 ns. `myproject_sim.v` and `myproject_vtr.v` each compile alone in Icarus (no simulation); the VTR file has 6
    `dpe` instances. The first run of the new names failed: Catapult reads `.verilog_files` relative to the header's
    folder, so the black box now names its core by absolute path.
  - **A correction.** The summary line "cosim: 0 differ from the oracle" of the first folder runs was not an RTL
    check: the testbench writes the C outputs into `rtl_cosim_results.log` too. The RTL check is SCVerify's
    comparator (RTL = C, frame by frame), with C = oracle; the line is gone.
- **2026-11-26, step 7: the C-RTL co-simulation passes.** On your word ("run the C-RTL co-simulation for atlas
  flow"), on `en4230429l`, the machine with Catapult Ultra 2026.1_1 and Questa 2025.3_2 (D5).
  - **The run** (`work/atlas/cosim/`): `make_tb.py` saves the example MLP 96 → 160 → 48 → 10, writes the graph
    check's 8 model inputs and the oracle's outputs as the testbench data, and writes the config; then
    `run_atlas_flow.py --config mlp_nldpe_cosim.yml --no-vtr` (128×64). The C simulation is the generated HLS code
    with our C++ model in each `<L>_ccore`. The RTL simulation is Catapult's RTL with `<L>_core.v`, `gemm_top` and
    `dpe` in each black box.
  - **The first run failed** (`run.log`): SCVerify found 6 wrong frames of 8, the RTL's outputs all 0. Questa runs
    in the project folder and did not find the 6 hex files, which the core named without a folder. The fix, on your
    go: gemm-ip-gen writes each hex file's absolute path into the package's core (`gen_core(..., hex_dir=)`,
    `flow.py`); the design doc §5 says so.
  - **The second run passed** (`run2.log`): the C simulation equals the oracle on the 8 inputs (0 of 80 values differ);
    synthesis passed in 1 min 12 s; SCVerify compared 8 frames and found 0 errors. **Measured at a 3 ns clock: 71
    cycles for one input, a new input every 26 cycles, 8 inputs in 253 cycles.** Three risks of the design doc are
    closed: Catapult accepts the black-box port ($8K$ = 768 bits here), it schedules the entry's `RUN` loop, and the
    preload and the fused mode after reset hold under Questa.
  - **Tests.** `nldpe.test_rtl` has a new test: a core with bare file names fails from another folder, and the
    package's core with absolute paths equals the oracle there (`rtl_check.simulate` gained `run_dir`). On this
    machine 10 of 13 pass (`work/atlas/cosim/test_rtl4.log`); the other 3 need yosys, which is not installed here.
  - Not done: VTR (your go, and a machine with VTR); `make_tb.py` is in `work/`, not in a repository; ATLAS's QoR
    parse printed "no report dir" for Catapult.
- **2026-11-25, the ATLAS work on GitHub, branch `Max`.** Ruthwik made the branch `Max` in atlas (at `f0bc14f`)
  and gave you write access to the submodules. On your word ("rename to Max everywhere"; "ruthwik give me writes
  to all submodule here. try it."): the local branches `nl-dpe` of atlas, gemm-ip-gen and hls4ml-gemm are renamed
  `Max` (the same commits); nl-dpe-fpl's `.gitmodules` says `branch = Max`; `CLAUDE.md`, the plan and the IP design
  say `Max`. Pushed by the agent on that word (dry runs first), bottom-up: hls4ml-gemm `Max` = `f5b3873` (new),
  gemm-ip-gen `Max` = `494206b` (new), atlas `Max` `f0bc14f..502bf31` (a fast-forward). This repository's push was
  denied by the session's permission settings; you pushed `nifa++` (`c9bbef8..b98955c`). The new-machine recipe of
  `docs/atlas_support.md`, run on a fresh clone, gives each repository the commit the one above names (44 s, 2.0 GB
  before `make setup`). hls4ml-gemm's remote is SSH on this machine (it was HTTPS, which cannot ask for a user name here).
  Before that, the push to hls4ml-gemm was refused (no write access) and atlas alone would not do: its commit names
  the two submodules' commits.
- **2026-11-23, the ATLAS work committed.** On your word ("lets wrap up the source files and edits we did and
  update the related docs. commit and push to github"). Before it: all four test files pass (14 + 9 + 13 + 12),
  the example passes all three checks (`work/atlas/final/`), `check_twins.py` passes. Bottom-up, each on its
  `nl-dpe` branch: hls4ml-gemm `f5b3873` (the manifest annotation, `GEMM_IP_CFLAGS`), gemm-ip-gen `494206b` (the
  target `nldpe`: package, C++ model, core RTL), atlas `502bf31` (the hook and `stop_after_package`, `nldpe/`,
  `example/nldpe/`, `example/configs/nldpe/` added with `-f`, the two gitlinks), then this repository on `nifa++`
  (the gitlink, the plan, the IP design, the tutorial chart, `CLAUDE.md`, this ledger, `memory.md`). Left out: the
  `dse/` reorganization and the edits in `rtl/spec/`, `sim/` and `dse/vtr/`, which are other work and stay as they
  were (staged or modified). **The push is yours** (the rule: the agent does not push). Then your word: the
  branches go to `itsruthwik`'s repositories as `nl-dpe` (D4, Decisions), and `docs/atlas_support.md` gained the
  new-machine setup. Before the push none of the three remotes had `nl-dpe` (`git ls-remote`),
  so a clone of this repository could not fetch the atlas commit its gitlink names.
- **2026-11-22, the docs in their latest form; step 6 done: the core RTL and its Icarus check at 128×64.** On your
  word ("make sure the plan and design doc are both consistent ... delte the stale/old content. we just need to
  keep the latest form. once you done, do the RTL check using smallest crossbar size 128x64").
  - **Docs.** `docs/atlas_support.md` (the plan) and `docs/atlas_nldpe_ip.md` (the IP's design) are written again
    in the present tense: the flow, how it is invoked, the decisions in force, the steps with their status, the
    open points. Out: the history, the closed questions, the rejected options, the old target names. The history
    stays here.
  - **The core** (gemm-ip-gen `src/targets/nldpe/rtl.py`, uncommitted): per GEMM `<L>_core.v` (the simulation
    core) and `<L>_core_vtr.v`, one preload file per crossbar, `<L>_tb.v`; `gemm_top` and `dpe`, both twins, are
    copied byte for byte from `rtl/` into `gemm_pkg/rtl_sim/` and `rtl_vtr/`, never changed. Row in: byte
    registers that shift out 8 planes. Row out: 7 kept planes per column, then a queue of the rows in flight
    (`QD` = 2 or 3), because a crossbar pass cannot stop while `en` is low; `tensor_slice` freezes its hard block
    there. Weights by `$readmemh`, the mode set each time `rst` falls. This queue is new in the design doc (§5):
    about $(QD + 2) \cdot 8N$ flip-flops, a risk row for VTR's first build.
  - **The check** (`atlas/nldpe/rtl_check.py`, `example/nldpe/mlp.py --rtl`; `work/atlas/step6/mlp_rtl.log`,
    `mlp_m64_rtl.log`): the rows the 8 model inputs give each GEMM on the simulator go through its core in Icarus
    12.0. All three cores equal the simulator: 0 of 1,280 / 384 / 80 codes differ at $M = 1$, 0 of 81,920 / 24,576
    / 5,120 at $M = 64$. **Measured latency 20 / 21 / 20 calls, the spec's estimate; 64 rows in 650 / 651 / 650
    cycles, the package's numbers.** `out_last` on row $M - 1$, no error flag. VTR cores: yosys counts 3 / 2 / 1
    crossbars, the graph's; `lint_rtl.py`: no runtime product.
  - **Tests** `test_rtl` 12 of 12 (`work/atlas/step6/test_rtl.log`, 20 s): 7 shapes with $V$ 1–3 and $H$ 1–3 in
    both modes with the latency 20 / 21 / 22; the largest sums; the fused byte (200 → −56, −200 → 0); 3 inputs of
    $M = 4$; `en` stalls of 1 to 200 clocks at 7 places (rows that complete in a stall come out in order on the
    next calls); rows 17 calls apart; a reset at 5 places in a row (all rows come again, the fused mode holds);
    rows 9 calls apart raise the error flag; the preload file of a partial crossbar; the twins' copies; the VTR
    core has no preload; a wrong weight in a preload file is caught. All four test files: 14 + 9 + 13 + 12 pass.
  - Not run here: Catapult. Next: step 7, on a machine with Catapult and Questa (D5), then VTR on your go.
- **2026-11-22, the invoke flow refactored to `tensor_slice`'s way.** On your word ("we should use the exact same
  way of invoking or packing despite we might need extra arg to specify the RxC sizes"; "just refactor our current
  nl-dpe invoke flow same as the tensor slice"; no `--package-only` option). The target is the plain name `nldpe`;
  the crossbar size is its knobs: `ATLASConfig.Model: {Target: nldpe, Rows: 128, Cols: 64}` (Decisions). Changed,
  uncommitted: `registry.py` is ATLAS's text again plus 4 lines (the name pattern, `_family` and the special tuple
  are gone); `targets/nldpe/flow.py` is one `TARGET` with the knobs `Rows`, `Cols`, `Mode` (none with a default;
  it reads them from the raw manifest, rejects a missing size and two sizes in one model); `passes.configure`
  reads `Rows` / `Cols` and rejects a per-layer target or size, a `Mode`, and the flow's own keys in HLSConfig;
  `run_atlas_flow.py` calls it before convert when the target is `nldpe` (5 lines). New: the config example
  `example/configs/nldpe/mlp/` (`config-files/mlp_nldpe_catapult_config.yml`, `keras/mlp_nldpe.keras` from
  `example/nldpe/mlp.py --save`); atlas's `.gitignore` has `configs*`, so they need `git add -f`, as atlas's own
  did. `example/nldpe/mlp.py` now takes `--R --C --M` (was `--target`, `--rows`) and defaults to
  `outputs/nldpe_mlp`, atlas's rule. Checked (`work/atlas/step5/`): atlas's own command
  `run_atlas_flow.py --config <our yml>` prints the annotated graph, makes the package and stops at Catapult, as
  `tensor_slice`'s does (`config_flow.log`); its package and manifests equal the script run's, byte for byte
  (`myproject.cpp` differs only by the 3 trace lines of the C check); the example at 100×40, $M = 3$: both checks
  equal (`knobs_100x40.log`); tests 14 + 9 + 13, all pass (`test_*_knobs.log`); plain `tensor_slice` still byte
  for byte as in step 1 (`plain_flow2.log`). Next: step 6 on your go.
- **2026-11-22, step 5 done: our gemm-ip-gen target with the C++ model, and the C simulation check.** On your word
  ("yes. go as recomemended": the design doc approved with IP1–IP4 as recommended, Decisions). Uncommitted, each on
  its `nl-dpe` branch.
  - **New:** gemm-ip-gen `src/targets/nldpe/` (`flow.py`: one `Target` per size from the name `nldpe_<R>x<C>`;
    `package.py`: per GEMM `<L>/<L>_gemm_ip.h` with the class `<L>_ccore`, the C++ model in `run()`, the
    `ac_blackbox` for synthesis, the stream entry; the dispatch header; the manifest with predicted cycles); atlas
    `nldpe/csim_check.py`, `nldpe/test_csim.py`, `--csim` in `example/nldpe/mlp.py`. The passes now put the mode in
    `gemm_ip_annotation`; `configure()` rejects a `Mode` in ATLASConfig.
  - **ATLAS's own files, 4 small edits** (design doc §6): `registry.py` (the name rule), `catapult_writer.py` (the
    annotation into the manifest), `build_lib.sh` (`$GEMM_IP_CFLAGS`), `run_atlas_flow.py` (`stop_after_package`).
    Plain ATLAS's `tensor_slice` example run again gives the same manifest, firmware and package as step 1, byte for
    byte (`work/atlas/step5/plain_flow.log`).
  - **The run** (`work/atlas/step5/mlp_csim.log`, `mlp_m64_csim.log`): the example 96 → 160 → 48 → 10 at 128×64
    through convert, write and gemm-ip-gen; the graph check; then the generated code compiled with the package (g++)
    and run by hls4ml's `trace()`: the three C++ models are linked (from the library's symbols), and for 8 inputs
    every GEMM's output and the model output equal the simulator's, 0 differ, at $M = 1$ and $M = 64$. Predicted
    cycles at $M = 64$: 650 / 651 / 650 (estimates: `CORE_LAT` 20 / 21 from the spec, not measured).
  - **Tests:** `test_csim` 13 of 13 (the C++ model alone through a g++ harness against the oracle: 9 shapes on 16×8
    with $K \in \{1, 15, 16, 17, 48, 49\}$, the extreme sums at 128×64, three row tiles, the fused byte 200 → −56 and
    −200 → 0; the protocol I1–I4: one `out_valid` per `in_valid` at `CORE_LAT`, `out_last` on row $M - 1$, rows 9
    calls apart abort; the registry names; the target's rejections; the flow at $M = 4$ and at 64×64; the mode
    survives a second `write()`; a planted wrong mode is caught; a library without the package is detected),
    `test_passes` 15 of 15, `test_graph_check` 9 of 9 (`work/atlas/step5/test_*.log`). One bug found by a test and
    fixed: the bare name `nldpe` passed as a target.
  - **Found on the way:** hls4ml's `trace()` builds the library again, so the flag stays set through it and each
    GEMM needs its `trace` attribute; gemm-ip-gen's shared normalization drops unknown keys, so the target reads
    `nldpe_mode` from the raw manifest.
  - Not run here: Catapult (the `ac_blackbox` branch and the entry's loop in synthesis). Next: step 6 (the core RTL
    and its Icarus check) on your go.
- **2026-11-22, step 4: the IP design doc drafted, `docs/atlas_nldpe_ip.md`.** On your go; it waits for your
  approval, no IP code written. From the code of gemm-ip-gen (the `Target` contract, the CLI's key forwarding, the
  package `tensor_slice` made in step 1) and of `rtl/` (`gemm_top`, `dpe`). The design: the ccore boundary is one
  whole row ($8K$ bits in, $8N$ out, `in_valid` / `out_valid` / `out_last`, a row every 10 calls, no back-pressure);
  the C++ model in `run()` (per tile the exact sum, the mode, the low byte; row tiles add modulo 256; `CORE_LAT`
  $= 19 + L_W$, an estimate from `rtl/spec/gemm.md` §5); the core RTL a wrapper around `gemm_top` (byte shift
  registers to planes and back; weights and mode preloaded, the mode after reset because `dpe` clears `mode_q` on
  reset; no RTL change); 4 small changes in ATLAS's own files (registry name rule, a writer hook for the mode,
  `$GEMM_IP_CFLAGS` in `build_lib.sh`, `stop_after_package`). Your decisions: IP1 (the mode's path), IP2 (the stop
  after the package), IP3 (the mode in RTL), IP4 (rows at the boundary); each has a recommendation.
- **2026-11-22, step 3 done: the graph check on `sim/`.** On your go. New on atlas's `nl-dpe` branch, uncommitted:
  `nldpe/graph_check.py` (each GEMM of the annotated graph built from `sim/`'s objects: a `Core` per tile,
  programmed with its block of $W$ in the GEMM's mode, the $M$ rows as $M$ passes, the row tiles' bytes added
  modulo 256; the oracle `gemm_ref.compute_gemm`, or `acam_transform(compute_y, MODE_ACTIVATION)` for a fused ReLU;
  the cycles `GEMM(core, K, N, mode).cycles(M)`), `nldpe/test_graph_check.py`, and `--check` in
  `example/nldpe/mlp.py`. `sim/` and `rtl/oracle/` only read. The example at 128×64, 8 inputs (all −128, all 0, all
  127, 5 seeded): every GEMM equal to the oracle (`work/atlas/step3/mlp_check.log`); cycles (simulator estimates)
  18 / 19 / 18 at $M = 1$ and 648 / 649 / 648 at $M = 64$ (`mlp_m64_check.log`: 10,240 + 3,072 + 640 codes per input,
  0 differ). Tests 9 of 9 (`tests.log`): shapes $K \in \{1, R-1, R, R+1, 3R\}$, $N \in \{1, C, C+1, 2C+3\}$,
  $M \in \{1, 3\}$ on 16×8, both modes; the extreme sums; the fused ReLU is the ACAM on the whole sum (200 → −56, not
  0); the row tiles add modulo 256; the example at $M$ = 1 and 4 and at 64×64; the printed cycles; a wrong value
  is caught (1 of 160 differ). Next: step 4 (the IP design doc) on your go.
- **2026-11-22, step 2 done: our passes, with the tiling over K and N.** On your go ("not only fuse the activation
  but also consider the tiling over K and N dimension"). The plan's stage 1 now states the tiling: a GEMM stays one
  node (one IP); $K$ in $\lceil K/R \rceil$ row tiles, $N$ in $\lceil N/C \rceil$ column tiles, the last of each
  partial; the row tiles' bytes add modulo 256; a ReLU fuses only with one row tile. On atlas's `nl-dpe` branch,
  uncommitted, 4 new files and no change in atlas's own files: `nldpe/passes.py` (151 lines: `configure` reads
  $R \times C$ from `nldpe_<R>x<C>` and sets `Flows`; the passes annotate, fuse, set_types, show, after
  `catapult:optimize`), `nldpe/models.py` (64), `nldpe/test_passes.py` (152), `example/nldpe/mlp.py` (29). The
  example 96 → 160 → 48 → 10 at 128×64 (`work/atlas/step2/mlp.log`): `gemm_fc1` [1, 96, 160] 1 × 3 (rows 96;
  columns 64, 64, 32), relu1 fused; `gemm_fc2` [1, 160, 48] 2 × 1 (rows 128, 32), relu2 in soft logic; `gemm_fc3`
  [1, 48, 10] 1 × 1; 6 crossbars. Tests: 12 of 12 passed (`work/atlas/step2/tests.log`): the tiles for $n$ = 1–299
  at sizes 1, 7, 64; the target names; the config; the fusion at $K = R$, none at $K = R + 1$, with $N > C$, at
  $K = N = 1$, none with a second reader; the example at 128×64 and at 64×64 (no fusion there); a bias and a 16-bit
  input rejected; 8-bit output types. Then $M > 1$, on your word ("we should also try M > 1 which should be a common
  case for large MLP"): hls4ml makes a Dense on $M$ rows one `Gemm` with `gemm_m` $= M$, so the passes needed no
  change; `models.mlp(rows=M)`, the example's `--rows M` (`work/atlas/step2/mlp_m64.log`: [64, 96, 160] 1 × 3
  fused, [64, 160, 48] 2 × 1, [64, 48, 10] 1 × 1), the table groups equal tile sizes ("2 x 64, 32"). Tests: 15 of
  15 passed, with $M = 2$ at $K = R$, $N > 2C$ (fused, 1 × 3) and $M = 64$ through 256 → 512 → 10 (2 × 8 and 4 × 1,
  20 crossbars). Next: step 3 (the graph check on `sim/`) on your go.
- **2026-11-22, step 1 done: plain ATLAS's tiny MLP, unchanged.** On your go ("go step 1. but no actual source file
  should be written"). No file written outside `work/atlas/step1/` (17 MB; the output folder set in memory by an
  inline command, the example's config untouched); the atlas trees have no change. (1) The flow
  (`work/atlas/step1/flow.log`): convert (9 nodes: `gemm_fc1` is a `Gemm`, $[M, K, N] = [1, 49, 32]$, with bias;
  `fc2` and `head` stay `Dense` in soft logic by the config; each ReLU is a `UnaryLUT`), write, gemm-ip-gen
  (`tensor_slice`: `gemm_pkg/gemm_fc1/` with the class `gemm_fc1_ccore`, `#pragma hls_design interface ccore
  blackbox`, `.verilog_files("gemm_fc1_core.v")`), then the stop at build: "Catapult HLS installation not found".
  (2) The C simulation here (`csim.log`; hls4ml `compile()` + `predict()`, g++, hls4ml's own GEMM model): 8 samples
  run; the class equals the example's stored output on 8 of 8, the values differ by up to 0.2 (0 of 8 bit for bit;
  the cause not checked). (3) `myproject.cpp` with `-DGEMM_IP_HEADER` and the package compiles under g++ (syntax only,
  `gxx_pkg.log`). Nothing committed. Next: step 2 on your go.
- **2026-11-22, the new plan: `docs/atlas_support.md`.** On your word ("confirm both changes and write the new plan.
  This new plan should over-write the exisitng plan"), after you described the flow and I compared it with plain
  ATLAS's code. The plan replaces the scope of 2026-11-03 in the same file (`git show c51f4ff:docs/atlas_support.md`).
  Six stages: convert + our passes, the graph check on `sim/`, write, our gemm-ip-gen target (ATLAS's `ccore` class:
  a C++ model of NL-DPE for C simulation, an `ac_blackbox` of our RTL for synthesis), Catapult, VTR. Steps 1–7, each
  on your go; step 1 (plain ATLAS's tiny MLP, unchanged) is next. Two decisions changed (Decisions). Nothing coded.
- **2026-11-10, restart from plain ATLAS.** On your word ("I would prefer a clean up and re-build the flow"; "just
  archive all the files and start from clean plain ATLAS flow"; checks: "Functional check only"), after you found the
  approach "very complicated" with "a lot unncessary files". Flow v1 (the plan's steps 1–6, 2026-11-04 .. 11-10,
  never committed) is in `work/archive/nldpe_v1_20261110.tar.gz` (35 MB, 2,629 files: atlas `nldpe/` and
  `example/nldpe/`, gemm-ip-gen `src/targets/nldpe/`, `docs/atlas_phase1.md`, `docs/atlas_flow.html`, `work/atlas/`,
  and the wiring in three atlas files as patches, each of which applies to the clean tree; a README inside). Run by
  you: `bash work/clean_nldpe_v1.sh --go`. atlas `f0bc14f`, gemm-ip-gen `5c16690` and hls4ml-gemm `c002b0b`, each on
  `nl-dpe` with no change, are the commits atlas pins: plain ATLAS. The leftovers that git ignores went on
  2026-11-21 (run by you: `bash work/clean_nldpe_v1_rest.sh --go`): v1's run `atlas/outputs/nldpe_mlp3` into
  `work/archive/nldpe_v1_20261110_rest.tar.gz` (4 files), the bytecode of v1's `run_atlas_flow.py` and two temp
  folders removed. Kept: `docs/atlas_tutorial.html` (version 4), `docs/atlas_support.md`,
  `atlas/.venv`. Every decision stands but one: a single functional check after the IP generator (v1's stage B, the
  hybrid co-simulation), and stage A is dropped (Decisions). The plan's page (artifact `MKFBP59DxsdzDQoTKpGiFx`) is
  stale and stays online until you delete it. Next: plain ATLAS's own example as it is, then a new short plan.
- **2026-11-10, tutorial version 4 and a stage-B fix.** Your questions (where `gemm_config.json` goes, how fusion is
  expressed, no functional-check stage) showed two errors and one bug. Page version 4 (`1794369392-5add`): a new
  stage "Functional check", drawn red dashed as not in ATLAS today, between the IP generator and HLS: the HLS code
  runs in C with each GEMM call on the IP's C model, every output compared bit for bit with a red NEW BACKEND
  "Reference model" written apart from the C model (ATLAS grades no model output: its C simulation only prints
  Keras's predictions beside the design's, and co-simulation compares RTL with that C run). The frontend bracket
  no longer says "no change" outright: extra graph passes (such as fusion) change the graph, the code and the spec.
  The bug: hls4ml's `compile()` writes the project again, so in the step-6 folders `gemm_config.json` had lost
  `acam_form`, `tiles`, `fused_from`. Fix: `nldpe/stage_b.py` `compile` puts them back (`config.annotate_manifest`)
  + regression test `test_the_manifest_keeps_the_annotation` (fails twice without the fix, mlp3 and wide); 196
  tests OK in 101 s (`work/atlas/manifest_fix_tests.log`); E1 rerun: 7,808 of 7,808 bytes, keys back. Uncommitted.
- **2026-11-09, a tutorial page of the flow.** On your word ("assume giving a presentation / tutorial in a
  conference ... a inputs --> box --> output form of every stage"): `docs/atlas_tutorial.html`, private artifact
  `WJMnKP5zaCH7qsHUBEeLEk`. It follows ATLAS from the user's side. Version 2, on your second word the same day ("a
  long back-to-back 5 stages ... regular flow inputs in white, external inputs in red") and your four answers: one
  chain top to bottom (Convert, Write, IP package, HLS, Implementation), each white box the output of the stage above
  and the input of the stage below, external inputs in one red with a tag (user spec / backend adds) on the left,
  the checks (stages A to D) drawn on the chain as side branches with what each needs, the real output lines of
  mlp3 below the chain; then what a backend adds and what changes in each output. Version 3, on your third word
  ("a neutrual prospective assuming any arbitary hardware backend ... ignore the stage A B C D values ... these
  words should be annoated/embeded inside the main flow chart"): the page is now the chart alone, no NL-DPE in it,
  the small type from atlas's own example (`example/configs/hgq2/mlp`, the tiny MLP on `tensor_slice`). Red tags are
  USER SPEC / NEW BACKEND; one check line per stage from atlas's own checks; a right lane says what a new backend
  changes. That claim was run: the same model through Convert, Write and the IP generator on `tensor_slice` and on
  `cmvu` gives byte-identical `firmware/`, `gemm_config.json` and `build_prj.tcl` (other files differ only by output
  path and stamp). HLS and Implementation are read from the driver, not run here. No code changed;
  `docs/atlas_flow.html` stays the plan's page. Throwaway: `work/atlas/tutorial_*` (13 MB), `work/tmp/tut/`.
- **2026-11-06, step 6 done: stage B, the hybrid co-simulation.** On your go ("good. go step6"), on the design you
  took ("how would you do step6? I am expecting a clean and minimium ATLAS flow"). The generated HLS code runs in C
  with the Python simulator behind every GEMM call, and every node is the oracle's. One new file, atlas
  `nldpe/stage_b.py` (190 lines): `simulator.build` (stage A's), hls4ml's `compile()` with the package's flags
  through `HLS4ML_EXTRA_CFLAGS`, a ctypes callback set through the header's `nldpe_set_backend` that runs the call's
  node on the simulator and records X and Y, hls4ml's `predict()`, `oracle.run`, stage A's `compare`. No tracing: an
  output node is checked by the model output, another GEMM node by the Y its call gave, another node by the X the
  GEMM reading it received. `--stage b` in the runner and the example; `stage_b_report` in `report.py`.
  **hls4ml-gemm** now has its one edit, on a local branch `nl-dpe` (from c002b0b1): `CFLAGS+=" ${HLS4ML_EXTRA_CFLAGS:-}"`
  in `templates/catapult/build_lib.sh`. Nothing else changed.
  - **Results.** E1–E4 through `--stage b`, 64 inputs: every node the oracle's (mlp3 7,808 of 7,808 bytes; wide
    25,216 of 25,216, its unfused ReLU run in C; tall 12,928 of 12,928; multipass 10,240 of 10,240, 8 rows per call);
    `work/atlas/step6_E1_mlp3.log`, `step6_E2_wide.log`, `step6_E3_tall.log`, `step6_E4_multipass.log`, each with
    `stageB.npz` beside it. 195 tests pass in about 90 s (`work/atlas/step6_tests.log`; 8 new, B1–B4). Fault
    injection on `stage_b.py`: 19 of 19 faults caught (`work/atlas/step6_faults.py`, `step6_faults.log`).
  - **Found on the way.** hls4ml's `predict` is the right check of the output path: my first version checked a
    GEMM output node by its call's Y, which never looked at what came out of the code; now an output node is always
    the model output. hls4ml's `compile()` rewrites `gemm_config.json` without our three keys (`gemm_pkg/` stays):
    harmless for the run, noted in the plan. One stale test case (`--stage b` as a bad argument) fixed.
  - Plan (515 lines: §3, §4.7, §5, §6.5 new, §7, §8, §10) and page (977 lines; version 22, published 2026-11-08
    on your word, after the artifact tools had stopped in the session of the 6th) updated. Nothing committed.
    Stages C and D wait for your approvals (the RTL change for ACTIVATION, each Icarus launch, D5's machine).
- **2026-11-06, later: step 5 trimmed to the minimum atlas flow.** You looked at the generated files ("too messy")
  and asked for the flow "as minimum and concise as possible, keep with the minimum atlas flow". atlas's chain stays
  as it is (convert → write → gemm-ip-gen → build); our target stays a gemm-ip-gen target, as every GEMM target of
  atlas is (I had proposed bypassing gemm-ip-gen; withdrawn). What went: the target's checks against the crossbar
  (it now writes the annotation down and refuses only a GEMM without one; 384 → 231 lines in `src/targets/nldpe/`),
  the run's node-by-node comparison with the graph and its report (`hls_code.py` 294 → 123 lines, `code_report`
  gone; the comparison is a test, H1), `graph_dump.json` and `hls_code.log` (the run prints the code, the
  annotations and the compile; `dump_graph` no longer passed). Our files in a project: `gemm_pkg/` (header, a tiny
  manifest, a one-line tcl) and three keys in `gemm_config.json`; the rest is atlas's. `run_atlas_flow.py` and
  `config.py` unchanged. 183 tests (150 + 14 + 19; `work/atlas/step5_tests.log`); E1–E4 rerun through `--stage
  code`, all compile (`step5_E*.log`, projects beside them; their stale `graph_dump.json` and `hls_code.log` are in
  `work/atlas/clean_work_atlas.sh`, yours to run). The `blackbox` field of `gemm_config.json` (`<layer>_core`,
  `gemm_pkg/<layer>/<layer>_core.v`) is hls4ml-gemm's convention for the IP's RTL: nothing of ours exists there until
  stage C writes the wrapper of `gemm_top` under that name. Plan (491 lines) and page (version 21) updated. Nothing
  committed. Then, on your word ("work/atlas has too much files"): `work/atlas/clean_work_atlas.sh` keeps the 40
  entries the plan, this ledger and memory cite (each step's tests and sensitivity logs, the E1–E4 logs and projects
  of stage A and of the code, the probes memory cites, `hybrid_poc/`, the doc backups) and deletes the other 97 (253
  of 279 MB: superseded probes and reruns such as `recheck_*`, `step4_faults2.py` and `rewrite_docs.py`, hls4ml's
  project archives, doc previews, one-off patch scripts, duplicate logs); where an older entry here cites one of
  those, it is history. Yours to run with `--go`.
- **2026-11-06, step 5 done: the generated HLS code.** On your go ("good. go step5"). atlas now writes the HLS code
  from the annotated graph with our IP package beside it, and the code is checked against the graph (plan §4.7).
  - **gemm-ip-gen** (local branch `nl-dpe`, made from 5c16690): our target, `src/targets/nldpe/` (`flow.py`,
    `package.py`), and its names in `registry.py` (6 lines; one name per crossbar size, `nldpe_128x64` today). The
    package is one header, `gemm_ip_combined.h`: per GEMM `nldpe::gemm<ID>` ($[M, K, N]$, $R \times C$,
    $V \times H$, the form); the IP entry `nnet::gemm_stream_const_weights`, a black box that hands $X$ to a
    backend; the hook `nldpe_set_backend`. No NL-DPE arithmetic in C++. Under synthesis the header stops with an
    error until stage C. The target refuses ACTIVATION at $K > R$, other tiles, a missing annotation, a bias, two
    moving operands, an array interface and weights that are not 8-bit codes.
  - **atlas**: `run_atlas_flow.py` now has 16 lines of ours and 2 changed (the passes' switch, the manifest hook,
    `stop_after_package`); `nldpe/config.py` `annotate_manifest`; `nldpe/hls_code.py` (read the written files,
    compare them with the graph, compile with g++); `--stage code` in `python -m nldpe` and in
    `example/nldpe/mlp3.py`. hls4ml-gemm is untouched.
  - **Results.** E1–E4 through `--stage code`: code = graph at every node, every weight file = $W$ (2,720, 17,024,
    9,472 and 64 codes), g++ compiles the code with the package (`work/atlas/step5_E1_mlp3.log`, `step5_E2_wide.log`,
    `step5_E3_tall.log`, `step5_E4_multipass.log`). 189 tests pass in about a minute (150 before, 19 on the target,
    20 on the code; `work/atlas/step5_tests.log`). Fault injection: 151 of 151 faults each made a test fail
    (`work/atlas/step5_faults.py`, `step5_faults.log`). The first run of that list caught 135 of 143: 6 faults were
    missed and 2 of mine were not valid Python; each became a test case or a repaired fault before the final run.
  - **Beyond the plan's G1, M1, M2, H1** (my choices, for you to confirm or change): H2, g++ must compile the code
    with the package; H3, the IP entry compiled into a library and driven by a recording backend (not the
    simulator: that is stage B). Also mine: the annotation lives in the package's header and in the manifest, and
    hls4ml's `parameters.h` stays as written; the target's tests sit in atlas `nldpe/tests/`; `--stage code` does
    not run stage A; a size outside the registry converts and runs stage A but stops at the package step.
  - **Housekeeping.** hls4ml leaves `<project>.tar.gz` beside a written project, and earlier test runs left 775 of
    them (1.6 GB) in `work/tmp/`. The tests no longer do. `bash work/atlas/clean_tmp_tarballs.sh` lists them and
    `--go` deletes them: yours to run. One command of mine ran without `PYTHONDONTWRITEBYTECODE` and `TMPDIR`:
    bytecode went into `atlas/nldpe/__pycache__` (git-ignored; none in `sim/` or `rtl/oracle/`), and a temp folder
    went onto `/tmp` and removed itself.
  - The plan (489 lines) and the page (version 20) say so. Nothing committed. Step 6, stage B, waits for your go.
- **2026-11-05, stage B is a Python/C++ hybrid co-simulation.** Your answer to "keep or drop": it needs no Catapult
  for a C++ run, and what it must be is a hybrid co-simulation, with each annotated GEMM call of the generated code
  offloaded to the Python simulator and compared with the oracle. The call is then the HLS template and black box
  with a hardware backend: the simulator now, our RTL IP later, stitched with the soft-logic RTL HLS generates.
  - Read and checked the same day: hls4ml's `compile()` builds the generated code with g++ into a shared library
    that Python loads (`ctypes`), so no Catapult is involved and the black box can call back into Python. A small
    library built here does it: C++ → the simulator's GEMM → C++ gave the oracle's bytes, 1,194 of 1,194, for
    three GEMMs ([8, 256, 64] REGULAR with two row tiles; [1, 64, 32] and [5, 100, 130] fused;
    `work/atlas/hybrid_poc/`). This checks the mechanism only, not atlas's generated code.
  - The plan (§3, §4.7 with a table of stage B against stage D, steps 5 and 6, B1, decisions 7 and 18) and the page
    (version 19) say so. There is no NL-DPE arithmetic in C++ at all now: the "value rule in a few lines" is gone.
  - Open, for stage D: Catapult's own C-against-RTL comparison wants a C reference behind the black box.
  - The plan is 424 lines. No code of the flow changed. Nothing committed.
- **2026-11-05, the plan and the page rewritten short.** On your word ("revise the plan and HTML in a concise and
  precise informative way"). The plan went from 529 to 405 lines (7,900 to 5,650 words) and keeps its section
  numbers, which the code cites; the page went from 9,070 to 5,460 words, in nine sections (version 18). One table
  per topic and no change-log text: the flow is one table of what each stage consumes, produces and checks, with
  its status; the steps are one table; the tests are 18 rows in three groups; E1–E4 and the five run-once shapes
  share one results table; two printed blocks stay of six. Dropped from the page: the figure of E1–E4 on crossbars
  and the three-part figure of stage A (the tiling figure, the graph-to-code-to-RTL figure and the results table
  cover them). Both documents are built from one script, `work/atlas/rewrite_docs.py`, so their tables agree. No
  code changed. Nothing committed.
- **2026-11-05, step 5 is the generated HLS code, not a C++ model.** I had described step 5 as "a C++ model of our
  GEMM that must equal the oracle", with a 1000-case harness (C1). Your correction: the C++ stage needs no C++
  version of the simulator, which exists in Python; what it must give is the generated HLS code with each GEMM
  annotated for NL-DPE and its activation fused in, so that HLS later maps each GEMM to our RTL IP and turns the
  other code into regular RTL for the full RTL simulation; and the plan and the page did not show this.
  - Read from the code the same day: atlas already writes that code from our fused graph (one stage per node;
    each GEMM a call `nnet::gemm_stream_const_weights<in, out, config>` whose config holds $M$, $K$, $N$ and the
    IP id; no stage for a fused ReLU). What is missing is NL-DPE's side: gemm-ip-gen does not know the target
    (`--describe nldpe_128x64` exits 1), so the package step stops; and the form and tiles are not in the package.
  - Both documents now say so. The plan has §4.7, "The generated HLS code" (the code, what each part comes from
    and what HLS makes of it, what exists and what step 5 adds); steps 5, 6 and D are reworded; C1 is withdrawn
    and H1 (the generated code is the graph) is new. The page has section 3, "From the graph to HLS code to RTL",
    with a table of stage A against step 5, a figure and the code (version 17).
  - One fact to weigh: Catapult needs a C body behind a black-boxed call, and every RTL IP of atlas ships one
    (`targets/sop4/package.py`: "a behavioral C++ twin"). Ours is the value rule in a few lines. Stage B (the
    generated code run in C, compared with stage A) is its one check before the HLS machine; it is now marked
    yours to keep or to drop.
  - The plan is 529 lines. No code changed. Nothing committed.
- **2026-11-05, the plan and the page revised for the state after step 4.** On your word ("revise the HTML and plan
  doc"), with your summary of what the flow handles: a regular Dense layer with or without an activation, in any
  shape; the decision whether its ReLU fuses; and automatic tiling when the simulator and the oracle are invoked,
  so a GEMM takes several tiles whenever $K > R$ or $N > C$. Confirmed, with these limits: no bias, ReLU the only
  activation, 8-bit values, one model input, a chain; with $K > R$ the ReLU cannot fuse and runs in soft logic.
  - Both documents now open with "What the flow handles today" (five rows: the Dense layer, any $[M, K, N]$, the
    fusion decision, the tiling, the check) and "Not yet". The plan's §4.6 states the tiling rule for both sides;
    the page draws it (a 256 × 128 GEMM on 2 × 2 tiles).
  - The tests are written as cases and conditions, one group per arrow of the chain (plan §6, page section 5),
    with what they do not show. Three stale model counts in the old matrix are corrected.
  - Runs behind the tiling claim, all simulator = oracle: mlp3 on 16×8 crossbars through the runner (4 × 4, 2 × 2
    and 1 × 2 tiles; `work/atlas/mlp3_16x8.log`), and four MLPs of other shapes at 128×64 from a scratch script
    (256 → 128 → 10 with 2 × 2 tiles; 300 → 200 → 70 → 5 with 3 × 4; $M = 3$ on 2 × 2; $M = 5$ fused on 1 × 3;
    `work/atlas/adhoc_shapes.py`, `adhoc_shapes.log`). They are not in the test suite, and no experiment at 128×64
    has $K > R$ and $N > C$ together; a model for it (E5) is open, yours to ask for.
  - The plan is 473 lines (400 before; the tests section is 54 of the growth). The page is version 16. No code
    changed; 150 tests pass (`work/atlas/recheck_tests.log`). Nothing committed.
- **2026-11-05, a GEMM is invoked as $[M, K, N]$ in stage A.** Your point after the graph-consumption report: the
  graph annotates each GEMM with $M$ and the input holds $M$ rows, so without $M$ the results cannot be lined up
  and the multi-pass latency is not captured. Before, our code read `gemm_m` but flattened every input's rows
  together with the test batch, on both sides, and took values only (my choice). Now (Decisions):
  1. `simulator.build` makes each `gemm` node a GEMM $[M, K, N]$: the kernel `GEMM(core, K, N, mode)`, a `Core` per
     tile with $W$ preloaded, and $M$;
  2. the model's `run` applies one model input at a time. A GEMM takes that input's $X$ ($M \times K$) as $M$ passes
     back to back, pass $m$ gives row $m$ of $Y$, and it returns the cycles of the $M$ passes, the simulator
     kernel's `cycles(M)` (its latency plus $(M - 1)$ times its interval);
  3. the oracle computes each GEMM from one model input's $X$ at a time.

  Every run prints $M$, $K$, $N$ per GEMM, $X$ and $Y$ per node, and each GEMM's cycles. E1–E4 give the same bytes
  as before (3,712, 4,736, 8,832 and 2,048 equal). Their cycles per input are the simulator's estimates, with no
  RTL run behind them: mlp3 18, 18, 18; wide 19, 18 (an adder level for the two row tiles); tall 18, 18; multipass
  88 = 18 + 7 × 10 (`work/atlas/step4_E1_mlp3.log`, `step4_wide.log`, `step4_tall.log`, `step4_multipass.log`).
  Check S5 is new; 150 tests pass in 14 s (`work/atlas/step4_tests.log`). 95 injected faults all fail a test
  (`work/atlas/step4_faults3.py`, `step4_sensitivity3.log`), among them "the cycles of one pass, whatever M", "the
  passes applied in reverse order" and "the whole batch applied as one input". One new test was wrong on its first
  run (it counted the oracle's own inner calls). Not built: the latency of a whole model (the simulator's
  `Schedule`, and a number for soft logic; left for now, your call the same day) and energy. `sim/` and `rtl/oracle/` are unchanged. The plan (§3, §4.6,
  S5, decision 15) and the page (version 14) show it. Nothing committed.
- **2026-11-05, stage A is the annotated graph consumed on the simulator.** Two corrections from you after step 4's
  report. First: the run showed neither the actual inputs and weights going in nor a comparison against the oracle
  (true: it printed only the oracle's own bytes). I then compared the simulator's crossbar with the oracle node by
  node, fed from a side record of the oracle's walk. Second, on reading that code: neither side visibly consumed the
  graph, and the simulator was not instantiated from it. Stage A is now what you described (Decisions):
  1. `simulator.build(graph)` consumes the graph: the simulator's kernel `GEMM(core, K, N, mode)` per `gemm` node
     (`sim/kernel.py`), one `Core` per tile (`sim/core.py`) with its block of the node's weights preloaded, the
     tiles checked against the kernel's own mapping, the wiring from the nodes' inputs and outputs;
  2. the model's `run(x)` applies the inputs, each node reading the node the graph wires to it, every crossbar once
     per pass (the kernel has no value path, so our code composes its crossbars as `gemm_top` does);
  3. `oracle.run(graph, x)` computes the same graph, and `compare` checks every node; a difference fails the run.

  On atlas's `nl-dpe` branch, uncommitted: `nldpe/graph.py` (what both sides read from the graph), `oracle.py`
  (`run`), `simulator.py` (`load`, `Gemm`, `Model`, `build`), `stage_a.py` (`inputs`, `compare`, `run`), `report.py`
  (the three-part print). E1–E4 give simulator = oracle at every node: 3,712, 4,736, 8,832 and 2,048 bytes of
  their GEMMs (`work/atlas/step4_E1_mlp3.log`, `step4_wide.log`, `step4_tall.log`, `step4_multipass.log`). Checks
  S1–S4 and A1–A4 pass: 144 tests in 14 s (`work/atlas/step4_tests.log`). 75 injected faults all fail a test
  (`work/atlas/step4_faults2.py`, `step4_sensitivity.log`), among them "the graph is not run on the simulator".
  `sim/` and `rtl/oracle/` are unchanged, with no bytecode in them. The tests caught one regression of the
  refactor (the oracle checked a GEMM's weights before its input shape), and three of the new tests were wrong on
  their first run. The plan (§3, §4.6, decision 14) and the page (version 12) show the graph-consumption step.
  Nothing committed.
- **2026-11-05, step 4 of the ATLAS plan: stage A.** On your go. On atlas's `nl-dpe` branch, uncommitted:
  - `nldpe/oracle.py`: finds this repository (`NLDPE_FPL`, or above atlas) and loads `gemm_ref` and `nldpe_ref`
    without writing bytecode into `rtl/`;
  - `nldpe/stage_a.py`: `inputs`, `compute` and `run`. Our oracle computes every NL-DPE node's bytes; the run prints
    them and saves `stageA.npz` (one `int8` array per node) and `stageA.log`;
  - `nldpe/__main__.py`, the runner (`python -m nldpe <model> --stage graph|a`), and `--stage a` in
    `example/nldpe/mlp3.py`;
  - the model `multipass` ($M = 8$, $16 \to 4$, ReLU) and the passes column of the printed graph.

  E1–E4 ran through stage A and printed their bytes (`work/atlas/step4_E1_mlp3.log`, `step4_wide.log`,
  `step4_tall.log`, `step4_multipass.log`). Checks P2 and A1–A4 pass: 109 tests in 11 s
  (`work/atlas/step4_tests.log`). Stage A's bytes equal a plain-numpy computation from Keras's kernels at every node
  of the 11 accepted models and of 12 model-and-size pairs on other crossbars; hand-worked cases agree; the fused and
  unfused values differ as the plan's §4.5 says (−126 / 0 and 0 / 126). 31 injected faults all fail a test
  (`work/atlas/step4_sensitivity.log`). Four of the new tests were wrong on their first run and were corrected (one
  assumed a temp folder lies outside this repository; `TMPDIR` is under `work/`). No wiring outside our folders
  changed. The plan and the page (version 10) show step 5 next. Nothing committed.
- **2026-11-05, the ATLAS plan revised before step 4.** You asked whether the plan needed changes; I checked its
  remaining steps against the code (the oracle, gemm-ip-gen's registry and CLI, hls4ml-gemm's GEMM entry point; two
  probes, `work/atlas/probe_nopkg.log` and `probe_tokens.log`). On your go the plan (`docs/atlas_phase1.md`) and the
  page (version 9) now say:
  - stage A's checks compare values (A1–A4, and P2 for the multi-pass model) in place of "runs, all 8-bit";
  - fusing changes the value: fused $\mathrm{trunc8}(\max(s, 0))$, unfused $\max(\mathrm{trunc8}(s), 0)$ (§4.5,
    test A3);
  - our code in atlas finds this repository through `NLDPE_FPL`, or as the repository that holds atlas;
  - each step ends with a command that prints its result (`--stage` in the example, the runner `python -m nldpe`),
    so the old step 7 is folded into steps 4 and 6;
  - another size is one more name in gemm-ip-gen's registry; a build without our package fails B1 at every GEMM
    (measured: 3 of 640 output bytes agree for wide, 1 of 640 for mlp3); stage B sets the nodes' `trace` attribute;
  - a GEMM with $M > 1$ rows is our multi-pass GEMM (`rtl/spec/gemm.md` §1; the gate cases run
    $M \in \{1, 2, 4\}$): accepted, with the model `multipass` ($M = 8$, $16 \to 4$, ReLU) as E4.

  The oracle's self-tests pass under atlas's Python (numpy 2.5.4). No code changed; nothing committed. Step 4 waits
  for your go.
- **2026-11-04, step 3 of the ATLAS plan: fusion and the 8-bit types.** On your go. In atlas `nldpe/passes.py`
  (uncommitted): `fuse` folds a ReLU into the GEMM before it when the five conditions of the plan's §4.2 hold (the
  GEMM takes the form ACTIVATION and records the ReLU as `fused_from`; the ReLU node is removed and its readers
  read the GEMM), and `set_types` gives every `gemm` and `act` node the output `fixed<8,8>`. The printed table
  gained the columns "fused in" and "output". The converted graphs now show the plan's §7: mlp3 3 GEMMs, 2 fused,
  3 tiles, nothing in soft logic; wide 2 GEMMs, none fused ($K = 256 > 128$), 3 tiles, its ReLU in soft logic; tall
  2 GEMMs, 1 fused ($N = 128$, 2 column tiles), 3 tiles. atlas writes its C++ project from the fused graph: mlp3
  has three GEMM stages and no ReLU stage, with `ac_fixed<8,8,true>` between them. Checks F1–F7 pass: 61 tests in
  6 s (log `work/atlas/step3_tests.log`), among them one graph edited by hand per fusion condition, and a
  comparison with hls4ml's own graph showing that only the fused ReLUs, the 8-bit types and our labels differ. Ten
  injected faults all fail (`work/atlas/step3_sensitivity.log`); the first run let one through, and that test now
  isolates its condition. Two risks retired: our passes sit at the right point of hls4ml's pass list, and removing
  a fused ReLU breaks no later pass. The plan and the page show step 4 (stage A) next (page version 8). Nothing
  committed.
- **2026-11-04, step 2 of the ATLAS plan: the annotation and its switch.** On your go. On atlas's `nl-dpe` branch,
  uncommitted: `nldpe/passes.py` (the annotation pass, registered with hls4ml as the flow `catapult:nldpe`, which
  runs right after `catapult:optimize`), `nldpe/config.py` (the driver's hook: for a Target `nldpe_<R>x<C>` a deep
  copy of the hls4ml config with `Model.NLDPE = {Rows, Cols}` and `Flows`; any other run untouched),
  `nldpe/report.py` (the annotated graph as a table), 5 lines in `run_atlas_flow.py`, and the tests. The example
  now names `nldpe_128x64` and prints the table: mlp3 gives 3 GEMMs labeled `gemm` (REGULAR, 1 × 1 tile each), 2
  ReLUs labeled `act`, 3 tiles. Checks N1–N4 and L1–L5 pass: 47 tests in 5 s
  (`cd atlas && .venv/bin/python -m unittest discover -b -s nldpe/tests -t .`, log `work/atlas/step2_tests.log`);
  they fail on five injected faults (`work/atlas/step2_sensitivity.log`); atlas's own `example/mlp3.py` still runs
  through the hook. Rules made precise on the way (plan §4.1, §4.4): a linear `Activation` is a cast, so `soft`; one
  error names every layer at fault; `Model.NLDPE` is closed to the caller on every target; with an NL-DPE target the
  caller may not set `Flows`, and the backend must be Catapult. Stage B's trace request moves to step 6. The plan and
  the page name the flow's stages without numbers (the numbers are the plan's steps), and show step 3 next. After
  your remark that the output never said NL-DPE: the driver now names the target, and our flow prints the annotated
  graph with what each node is mapped to (`NL-DPE: gemm_top`, or soft logic), in every NL-DPE run and in its
  `atlas_run.log` (page version 7). Nothing committed.
- **2026-11-04, step 1 of the ATLAS plan: the test models.** On your go. On atlas's `nl-dpe` branch, untracked:
  `nldpe/models.py` (one builder, `mlp()`, and 13 named models: mlp3, wide, tall, the fusion edge cases, a biased
  one, a 16-bit and a fractional input, one attention head; seeded 8-bit integer weights),
  `nldpe/tests/test_models.py`, `example/nldpe/mlp3.py`. The check (P1): every model converts with atlas as it is,
  to the expected graph. 14 tests pass in 3 s (`cd atlas && .venv/bin/python -m unittest -b nldpe.tests.test_models`,
  log `work/atlas/step1_tests.log`); they fail on a wrong $K$, a weight off by one and a wrong input width
  (`work/atlas/step1_sensitivity.log`). Found: a GEMM with a second reader gets a `Clone` node after it; hls4ml
  sizes a weight type from the weights (`ufixed<7,7>` for one weight of 89), so the 8-bit rule now reads "fits a
  signed 8-bit code" (plan §4.3, §4.4); atlas's venv has no pytest, so our tests use `unittest`. The plan and the
  page show step 1 done and step 2 next (page version 5). Nothing committed.
- **2026-11-04, `make setup` and the phase-1 design doc.** On your go: `make setup` (exit 0; `atlas/.venv`, Open
  items 6 (d)). A probe (`work/atlas/probe_mlp3.py`, log `work/atlas/probe_mlp3.log`) ran a bias-free int8 mlp3
  through atlas's convert and write (Catapult backend), then hls4ml's C simulation. It found 6 nodes as expected
  (each ReLU's output type already wraps to 8 bits, our ACTIVATION form). The C simulation builds and runs here with
  g++; per-node `trace()` exists; GEMM weights are stored $N \times K$; `GEMM_IP_HEADER` switches a package in.
  The design doc is `docs/atlas_phase1.md`: stages A and B of the MLP example, rules, the test and experiment
  matrices, build order, risks. Found while writing it: fused and unfused activations give different bytes (the
  ReLU sees the full sum or the wrapped byte), so a model's output can depend on $R$; for a fully fused MLP with
  integer quantizers, Keras is an independent reference (modulo 256; dropped the same day, below). Reviewed the
  same day (`/arch-review`, round 1: 17 findings, 15 taken, 2 rejected) and revised; you accepted the review's
  changes (Decisions; the doc's §9 items 4–7 after the rewrite). Then your direction (Decisions): phase 1 shows the backend fits into
  atlas's flow, the oracle is the only reference, nothing is compared with Keras; then D2, one DPE size first
  (128×64) and the RTL rule (copied, never rewritten without your approval). The doc is rewritten short as the plan
  (453 → 242 lines). The flow page `docs/atlas_flow.html` is redrawn for the plan (the flow with its checks, the
  work boundary, the three models on 128×64 tiles, the steps with status and approvals) and republished (artifact
  `MKFBP59DxsdzDQoTKpGiFx`, version 4). Nothing committed.
- **2026-11-03 (night), the ATLAS flow corrected.** You: "For a given transformer based model in Keras, there
  basically 4 types of operators: GEMM (weight-static/stationary), DIMM, softmax and other activations. what I want
  is: build a flow that we can use the template RTL we developed in dse/ to map the GEMM, DIMM, softmax and
  activations to our nl-dpe block. [...] Keras --> HLS4ML --> GEMM/DIMM/activation/softmax and other soft logics -->
  NL-DPE templated RTL for GEMM/DIMM/softmax/activation + soft logic in C++ --> HLS flow --> complete RTL. and
  specifically for a layer like GEMM->activation, we can pack the GEMM and activation together and map to one single
  NL-DPE tile if the GEMM fit inside the whole NL-DPE tile so that the ACAM can perform the activation." The
  evening's reading (a generator of our own that skips HLS) was wrong; its Decisions row is superseded. The page
  `docs/atlas_flow.html` (private artifact `MKFBP59DxsdzDQoTKpGiFx`, version 2) draws this flow;
  `docs/atlas_support.md` §3–§5 rewritten; Open items 6 updated. Found while drawing it: the crossbar already has
  the ReLU form (ACTIVATION, $\mathrm{trunc8}(\max(y, 0))$, `rtl/spec/xbar.md`); `gemm_top` wires REGULAR into
  every tile (`rtl/vtr/gemm_top.v:83`); the fusion needs $K \le R$ only ($N$ may span tiles, each with its own
  ACAM); atlas has IP slots for `Gemm` nodes only (constant-weight and two-operand), none for Softmax or Activation;
  atlas's attention examples break our guards ($L$ = 12 and 8), so ours start at $L$ = 32. Nothing committed.
- **2026-11-03 (evening), the direction for ATLAS; the tree revised after the refactor.** You: "I think all of the
  kernels/operators we dont have a standard support and we can only do: model graph → spec → RTL template/wrapper
  → complete RTL for models. I think this is the whole point of the ATLAS flow: we define our own backend, specs
  and have some wrappers to glue the frontend and HLS/RTL template." So the NL-DPE support is a backend of our own
  behind atlas's frontend, not a per-GEMM IP matching hls4ml's numerics (`docs/atlas_support.md` §3–§5, revised):
  D1 is resolved (the spec defines the numerics, our oracle is the golden, accuracy by the oracle on the dataset),
  D3's order changes (phase 1 = the design doc, the frontend run on fc / mlp, the generator for Dense + ReLU models
  end to end through VTR), D2 and D4 stay (Open items 6). Then "revise the repo": the pointers of the old `v3/`
  layout fixed in `rtl/spec/{architecture,dimm,softmax,softmax_acc,top,xbar}.md`, `dse/docs/{experiment,
  attention_stages}.md`, `dse/README.md`, `dse/results/old/README.md`, `sim/legacy/{README,simulator}.md`,
  `sim/nl_dpe.json` (a note) and `dse/pipelines.py` (the page footer; `results/stages/pipelines.html` carries the
  old text until regenerated, Open items 5); references to git history (`8acf73c:v3/...`, `v2/sim/rtl/...`) stay as
  they are. Left alone: the RTL twins' header comments, which cite `v3/ip/...` (Open items 7). Smoke after the
  edits: ALL PASS (`work/tmp/smoke_revise.log`). Nothing committed.
- **2026-11-03 (late), the ATLAS stage moves here** (you: "I want to continue the ATLAS work in the nifa++ branch",
  then "I will use the nl-dpe-fpl folder and checkout to the nifa++"). The author's folder `nl-dpe-fpl` now checks
  out `nifa++`; the worktree is gone; `main` gets no new work (its record: `75cea36`). `atlas/` is a submodule here
  (`git@github.com:itsruthwik/atlas.git`, `branch = nl-dpe`; gitlink `f0bc14f` = atlas `main`), its branch `nl-dpe`
  local on `f0bc14f` (not pushed), its submodules HGQ2 `39997df`, gemm-ip-gen `5c16690`, hls4ml-gemm `c002b0b`
  (`origin/atlas`, nested ones included). gemm-ip-gen is private: a fresh clone needs the SSH override before the
  nested update (`README.md`). The scope, written on `main` the same afternoon after reading both sides, is
  `docs/atlas_support.md` (paths mapped to this layout); its decisions are Open items 6. Nothing designed or coded;
  no `atlas/.venv`; Catapult, Questa and Vitis are not on this machine (iverilog, yosys, verilator and VTR are).
- **2026-11-03, the branch `nifa++`: the tree laid out as `rtl/`, `sim/`, `dse/`** (you: "wrap up the code and upload
  to github so my collaborator will take on the new branch nifa++ without knowing the messy status of current
  implementation"). From `main` at `30c7092` (built in a worktree, removed since): 243 files moved out of
  `v3/` (`git mv`, history kept), 633 legacy files dropped from the tree (`rtl_flow/`, `paper/`, `archive/`,
  `benchmarks/`, the root `dse/`, `softmax_study/`, `coffe_flow_22nm/`, `nl_dpe/`, `v1-v2/`, `docs/`, the root
  scripts; from v3 `PLAN.md`, `README.md`, `docs/architecture_page/`, `tools/{copies,f1_check,cleanup_*}`,
  `simulator/tests/{checkEquivalence,freezeReference}.py`). The legacy simulator is the package `legacy` in
  `sim/legacy/`; the simulator in `sim/` is the default. New: `dse/price.py` (the 90 builds priced by `sim/`),
  `dse/show.py` (the rankings as terminal tables), `dse/smoke.sh` (the chain in a minute), `rtl/README.md`,
  `sim/README.md`; `README.md`, `CLAUDE.md`, `memory.md` and this file rewritten.
  - **Gates on the new tree, all exit 0:** `check_twins` (+ self-test), `lint_rtl` (7 VTR twins, 0 products),
    `check_head_params` (54 builds), `gen_arch --check`, the legacy simulator's ten tests, `data --self-test` and
    `--check-old` (5/5 against git), the self-tests of `rank` (26), `breakdown` (66), `fc_breakdown` (68),
    `attn_phases` (28), `results_page`, `config_table` (301), `vtr_dse`, `dse_resume`, `dse_watch`, `price` (9),
    `sim/tests/testSchedule`. `run_all.sh` on a scratch copy reproduces every priced table, ranking and JSON of
    `dse/results/` byte for byte; the two HTML pages and `attn_config_table.md` changed only in the paths they name
    (regenerated), the PDFs only in their creation dates (not regenerated).
  - **The smoke** (`bash dse/smoke.sh`, 1 min): every step passes. `sim/tests/testCore.py`'s `testProgram` now accepts
    the int32 weights `Core.program` stores (it demanded int64 since 2026-10-26; your decision, 2026-11-03).
  - **`sim/` against the legacy simulator** on the 90 builds (`price.py`): FC cycles −4.2 … −5.3 %, attention cycles
    −7.9 … +12.6 %, energy within 0.3 %; the same Pareto fronts; one order swap inside the cross-family ADP front
    (512×128 and 128×64, tied at 0.513 / 0.514 before).

## Decisions

| date | decision | by |
|---|---|---|
| 2026-10-12 | v3 is a fresh start. v2 is the frozen reference; v3 copies from it with a sha256 lock and never imports it. | user |
| 2026-10-13 | Six attention shapes, 2 per application including 2 jet tagging; $n$ taken to a power of two (`experiment.md` §3.2, App. A). | user |
| 2026-10-13 | The earlier attention DSE is not a valid experiment and is not re-run. The FC results (48 VTR + 48 priced rows) are reused as the v3 FC snapshot. | user |
| 2026-10-14 | Folder `v3/`; build-time $n$; `dse_v2` step 7 and `simnext` frozen. | user |
| 2026-10-14 | Mapping search adopted: $P_{proj}$ {1, 2, 4} × $N_E$ $\{d, 2d\}$, including the $P_{proj}$ RTL work. | user |
| 2026-10-14 | The attention row is one head of textbook attention: the Q / K / V projections plus the attention core. No output projection; no `NH` parameter. | user |
| 2026-10-14 | General modules only: GEMM, tiled DIMM, and online softmax with its accumulator. `att_ctrl` is the only attention-specific logic; there are no glue modules; every module-to-module edge is push + credit. | user |
| 2026-10-14 | The projections use `gemm_top`, unchanged. The LOG conversion sits in the DIMM's operand ports. | user (recommendation accepted) |
| 2026-10-14 | The o-carry becomes the online softmax IP's second module, `softmax_online_acc`. | user (recommendation accepted) |
| 2026-10-14 | Extent rule: every pass loads and drains only the rows and columns in use, at most $I = \min(R, C)$ for a conversion, the softmax included. | user |
| 2026-10-14 | The DIMM farm is cut into slices of $X_S = 16$ crossbars, fixed. The DSE searches $N_E$. | user |
| 2026-10-14 | Simulator: one behavior model per module. Values, cycles and counts come from one execution; the oracle stays independent; closed forms are tests only. | user |
| 2026-10-14 | `simulator.md` reviewed and accepted, with its speed targets. The platform layer stays: NL-DPE is the only platform implemented, and the layer stays open for Azure-Lily later (nothing built for it now). | user |
| 2026-10-14 | Testbenches preload the crossbar weights at zero simulated time (`$readmemh`, then a hierarchical write of each `dpe`'s `weights` and `mode_q` after every reset); no cycle-by-cycle weight strobes, in any case (R8). | user |
| 2026-10-14 | Simulator code is written in a general way and kept as simple as possible, without over-engineering: module models are wirings of shared stages. You review it and take control of its future development. | user |
| 2026-10-14 | The DIMM closes on GATE 2 (64×64) and the VTR smoke (128×128). The RTL gates have no mutants, no credit-never case, no weight-strobe case and no runs at the 432 candidates' parameter sets; the model covers those builds (`architecture.md` §7). | user (recommendation accepted) |
| 2026-10-15 | The PV B credit (edge E3) is 4 rows per GEMM copy (was 2), with an order rule on X: the copies' bursts start in token order. The PV DIMM keeps its 2 row registers per copy; no DIMM RTL change (4 registers per copy was the alternative). The model raises on a violation. | user |
| 2026-10-15 | "Layer" renamed to "head" in v3 (`att_head`, gate H, `head_params`, ...): the row is one attention head. | user |
| 2026-10-15 | No further functional RTL simulation for the head: the bring-up and gate H (64×64) cover the other heads; the DSE shapes and configs rely on the model (pinned by these gates) and on the VTR runs. | user |
| 2026-10-15 | F4 closes on the bring-up (5) plus gate H (6 heads: late and slow X, a late start, $N_E = d$, $V = 3$, $d = 64$), the softmax R ≠ C case (128×64) and the VTR smoke; the 7 corpus cases that repeated the bring-up are dropped. Then stop and discuss $N_{EP}$ and the tiling / mapping parameters before F5. | user (recommendation accepted) |
| 2026-10-15 | **One fixed mapping for every attention shape, no search:** $P_{proj} = 4$, $N_E = d$, $N_{EP} = 2d$, $N_{EXP} = 2$, $N_{OC}$ by the floor rule, $B_{kv} = 16$, $X_S = 16$, $B_q = S$ (`experiment.md` §4.2). Rule: every stage keeps up with its producer and consumer, with as few resources as that needs. No candidate sweep, pick rule or calibration VTR; the DSE is the 72 builds; no new functional runs for them. | user |
| 2026-10-15 | **Cycles = compute cycles:** from `start` to the last run's last $O_8$ written into the accumulator's `e_mem`; the final O read-out is not counted (earlier runs' read-outs stay inside: they delay the next run). Superseded the same day by the next row. | user |
| 2026-10-15 | **The fixed mapping uses $P_{proj} = 1$ and $N_E = 2d$**, the configuration the head smoke synthesized (was $P_{proj} = 4$, $N_E = d$); the rest is unchanged ($N_{EP} = 2d$, $N_{EXP} = 2$, $N_{OC}$ by the floor rule, $B_{kv} = 16$, $X_S = 16$, $B_q = S$). These are the `head_params` defaults. | user |
| 2026-10-15 | The Fmax work ends at fix 1 (no more VTR smokes or seed checks before the DSE). The final head RTL (fixed DIMM, no O reader) is the DSE's RTL; its smoke gave 116.4 MHz on seed 11 (129.6 on the circuit before the O-reader removal, same DIMM path class), and the DSE's 3-seed mean measures it. | user |
| 2026-10-15 | An RTL change is validated by one 64×64 head run (correctness) and the 128×128 head VTR smoke (synthesis). No module-alone smokes or module corpora. | user |
| 2026-10-15 | `gemm_top`'s reduction tree is held as one wide register in both twins (stage $s$, slot $k$ at bits $32(s \cdot NSLOT + k)$), not a 2-D array: with $V > 1$ Yosys collected the array into one memory with a port per access, in the 21 DSE builds with $d_m > R$ (found by the VTR driver's elaboration check). Validated by the 64×64 head run with $V = 3$ (`H_v3_p2`). | user |
| 2026-10-16 | **Across the families: the area-delay product.** Each config's ADP score per family (area × latency ÷ the largest on each workload, geometric mean over the family's workloads); x = FC, y = attention; the Pareto front of that plane. Replaces the geometric mean of the separate area and latency scores (the two families' fronts hold different configs). | user |
| 2026-10-16 | **Latency vs area only, replacing EDAP:** per workload, area ÷ the largest area and latency ÷ the highest latency (lower is better); geometric mean over a family's workloads; across the families, the geometric mean of the two family scores; the result is the Pareto front per family and across the families. | user |
| 2026-10-16 | **The raw data only, no seed resampling:** the rankings, the cross score and the figures use each build's Fmax as measured (the mean of its 3 seeds); no 2,000-draw resampling, no seed bands or rank-1 shares. | user |
| 2026-10-16 | **Cross-family ranking:** each config is the point $(1 - G_{FC}, 1 - G_{ATT})$ (1 − EDAP score per family); the origin is the ideal and the config closest to it (distance $d$) is the best. Replaces v2's deferred combined ranking (its max-min pick would be 256×128). | user |
| 2026-10-15 | **No O read-out in the cycles, in the simulator and in the RTL:** the read-out is set by the 40-bit port, not by the crossbar size or the mapping. Implementation (you, the same day, after the first version's extra memory): **no O reader**; the head outputs the final $O_8$ values, `o_v` (1 bit) + `o_d` ($N_{OC}$ × 40 bits), as the normalize jobs drain them, and the O projection reads them (`rtl/spec/softmax_acc.md` §10 item 7). `run_done` pulses at the run's end, so the head's `done` = the last run's $t_{o8} + 2$, and $T = t_{done} - t_{start}$ (`experiment.md` §5). | user |
| 2026-10-17 | **v2/ is untracked and removed from the tree** ("now we are fully committed to v3"). Its last state is the tag `v2-final` (the author's clone only). | user |
| 2026-10-17 | **One ranking notation for both views:** per workload, score = value ÷ the worst config's value (1 = the worst, lower is better); $G_X$ = their geometric mean over a family's workloads, $X$ = A, D, E, ADP, EDAP. The EDAP view changes from best ÷ EDAP (higher is better) to this; its ranks and every Pareto front stay; its cross-family distance is now from the origin of $(G_{EDAP}^{FC}, G_{EDAP}^{ATT})$ (`experiment.md` §5). | user |
| 2026-10-17 | **The pass price: the whole array fires every time, only the rows in use are read, outputs full.** The $R \times C$ cells, the ACAM on every column, the output buffer and the output drain are charged in full; the input-buffer bytes and the input port words follow `ROWS_USED` (P29). The earlier full-array price on both sides overcharged every conversion pass on $R > C$ arrays and every GEMM pass with $K < R$ (`sim/legacy/platform/prices.py`). | user |
| 2026-10-17 | **Area and energy splits per config** (the (b) and (c) panels): attention = the geometric mean of each share over its 6 shapes; FC = the share of the total summed over its 4 shapes. Energy parts: DPE passes, CLB adds + compares, the passes' block-RAM port traffic, memory bytes. **Superseded 2026-10-27:** the geometric mean for both families, the bars normalized to the lowest config. | user (recommendation accepted) |
| 2026-10-18 | **`dse/results/` holds both families, one VTR table and one priced table each.** `rank.py` and `breakdown.py` read the two priced tables and never run the simulator. The FC shapes are `space.py FC_SHAPES`; v2's own FC rows and ranking are the regression reference in `sim/legacy/tests/ref/`. | user |
| 2026-10-18 | **The simulator drains all C columns on every pass** (your own edit of `core/crossbar.py`), **the RTL keeps the early-stopping P29 drain.** Energy and timing both charge the full output side. The model is therefore not RTL-pinned for passes with COLS_USED < C (3–8 % of the attention passes at C = 128 and C = 256). | user |
| 2026-10-22 | **The row-parallel crossbar tile, area side first.** Each crossbar gets $R$ data pins in and $C$ out, plus the 7 control inputs and 5 status outputs. Tile: $H = \lceil \max(R+7, C+5)/60 \rceil$ and $W = \lceil (A_{logic} + A_{xbar}) / (2239\,H) \rceil$; every cell is charged 2239 µm², routing included. $A_{xbar}$ is COFFE's row-parallel local input crossbar (quoted in `sim/legacy/tests/testArea.py`). XML: pins `spread`, the CLB's Fc (clock 0), switch blocks everywhere. Held: the mapping counts, and channel width 300 (`experiment.md` §5.1). | user |
| 2026-10-22 | **The row-parallel pass:** 1 cycle loads a bit plane, 1 fires it, and 8 drain. The ACAM fires at cycle 9 and the drain starts at cycle 10, when the next load may start. There is no second accumulator or output register. Back to back, a pass starts every 10 cycles; alone it takes 18 (`rtl/spec/architecture.md` §1). | user |
| 2026-10-22 | **Bit planes on the wire:** a window is 8 plane words, LSB first; an element wider than 8 bits uses $\lceil E/8 \rceil$ lanes; 10 cycles per pass back to back, 18 alone; soft corner-turns where whole values are needed (`rtl/spec/architecture.md` §3.1, `rtl/spec/xbar.md`). | user |
| 2026-10-22 | **Every stream around the crossbars widens to $I$ bits per cycle as planes**, including the softmax score reader and the head's X and O. The mapping counts and the credit sizes are held ($N_{OC}$ by the 40-bit floor rule, `PB_CAP` = 4, two $\log P$ slots). Energy keeps its per-byte accounting. | user |
| 2026-10-23 | **No interim re-pricing:** the DSE results come only from the full flow (bit-plane RTL, VTR of every build, then pricing). | user |
| 2026-10-23 | **Held design choices of the bit-plane RTL:** 2 $\log P$ slots (`LP_CAP`, PV `A_SLOTS`); the accumulator's LOG feed at $I/8$ lanes (`PRE_LOG` 17). | user (recommendations accepted) |
| 2026-10-23 | **The small sizes:** 64×64 for the functional check of the adder branch; **128×64** for the functional check of the crossbar-add branch and for the smokes (the smallest array with $R \ge 2C$, the same $I$ as 64×64, the DSE's best attention config). | user |
| 2026-10-23 | **One arch folder, one set of result files.** `dse/vtr/arch/` holds the 9 row-parallel XMLs (`dse/vtr/gen_arch.py`, templated from its own 128×64 member; `--check` regenerates all 9 byte-identically). The DSE sweep regenerates the live VTR tables in place (a build's line replaced as it completes; lines of builds outside the run leave the table at the first write). The pricing scripts take each row's mapping from the table (N_E), so the tables stay self-consistent whichever run they hold. | user ("creating a new separate folder/paths make our experiment very inconsistent") |
| 2026-10-26 | **VPR's counts are the reference; the simulator's memory prediction is an estimate, not a gate.** The area counts VPR's CLBs, crossbar tiles and memory blocks; the model's block prediction (below VPR's count on 53 of 54 attention builds, by up to 16 %) is reported beside it and sets no flag. | user ("we use VPR results as the reference. our simulator is only a estimate not the golden value") |
| 2026-10-26 | **FC-2048x256@512×64: Fmax = the mean of seed 11 and the first two of 15 more seeds to finish routing.** Seeds 13, 17, 19 and 23 are unroutable at channel width 300 (the only such build of the 90); the primes 29–89 ran in parallel (VPR alone on the build's netlist); the first two routed seeds to finish were 31 and 47, so the row counts 11, 31 and 47 (272.4 MHz). The other routed seeds (29, 41, 67) are noted "routed, not counted"; the pages say so (`data.seedExceptions`). `vtr_dse.SEED_PICK` holds the pick. | user ("spawn all the primes seeds and collect the fastest 3 seeds results"; "11 + first 2 to finish") |
| 2026-10-23 | **64×64 joins the design space: 9 configs,** $R \in \{64, 128, 256, 512\}$, $C \le R$ (54 attention + 36 FC builds, 90 in the sweep). It is also the functional-validation size, so the square-array branch of the DIMM (the adders in logic) gets measured by the sweep itself. | user ("space.py does not have the 64x64 case ... you missed the key case") |
| 2026-10-23 | **The crossbar port's traffic is priced on the row-parallel interface:** the port is $R$ bits in and $C$ bits out per cycle, so a pass moves $P$ planes of the rows in use in and $P$ planes of every column out, priced per bit (`nl_dpe.json` `port`, `energy_pj_per_bit` 0.0012375 = the block-RAM access price per bit of its 40-bit port). | user ("input bits equal to R bits per cycle and output bits equal to C bits per cycle") |
| 2026-10-23 | **The crossbar tile's data pins are not swappable** (`equivalent="none"` on both input ports): with `full`, VPR routes and then aborts in its post-route pin fix-up (`post_routing_pb_pin_fixup.cpp:559`, exit 134). The fix stays on our side (the arch XML is our input; no VPR analysis); the tile's area keeps charging the local input crossbar. | user ("drop the equivalent full and rerun only the VTR smokes") |
| 2026-10-23 | **The DIMM feed, rule C: the log-domain add uses spare rows where the array has them.** Where $R \ge 2C$ the EXP crossbar's weights are the identity stacked twice (rows $r$ and $I + r$ to column $r$, $2I$ rows in use) and the row sum is the add, so the $I$ bit-serial adders per crossbar go; on a square array ($R = C$) the adders stay. Rejected: rule A (adders everywhere) and rule B (the add everywhere: a square array would use half its columns per pass). Values and every latency unchanged; EXP passes use $2I$ rows (energy). | user |
| 2026-10-23 | **The QK farm is $N_E = d$** (the model on the 48 builds: +0.7–7.1 % cycles, median +2.0 %, energy unchanged, $d$ fewer crossbars). $N_{EP}$ stays $2d$: the PV farm is rate-matched to the softmax's 2 EXP crossbars; every smaller $N_{EP}$ overruns the P stream. | user |
| 2026-10-23 | **The DIMM's RTL simplifications with the revision:** the B word register loads once per job and rotates; the drain input is $(e \wedge d_{on}) \oplus s_A \oplus s_B$ with the signs captured at the MSB plane; the root accumulates in right-shift form. Values and latencies unchanged (`rtl/spec/dimm.md` §4, §10 item 11). | user ("optimize the DIMM logics so it is structurally simpler") |
| 2026-10-23 | **FC is synthesized again** with the bit-plane `gemm_top` and the row-parallel XMLs, and gets its own GATE-2 corpus at 64×64 (several row and column tiles, partial extents). | user |
| 2026-10-23 | **The soft-logic trims:** the DIMM drain registers each count once (`OUT_LAT` $10 + [n_s > 1]$); E4 and E8 carry value words (neither end is a crossbar), so the consumers' input corner-turns go; the accumulator's corner-turns and the EXP hold are single buffers (`LOG_GAP` 16, `EXP_GAP` 17). | user |
| 2026-10-27 | **No DAC in the crossbar's area or energy** (less than 1 % of both). | user |
| 2026-10-27 | **The crossbar's buffers are counted in bits:** the input buffer holds one plane ($R$ bits), the output buffer the $C$ outputs of $P$ bits; one entry is 8 bits, so a bit costs 0.1729 µm². One tile changes: 512×128, from 3 × 9 to 2 × 9 (`experiment.md` §5.1). | user ("one entry is 8 bits. I just checked the NL-DPE paper") |
| 2026-10-27 | **The tile change is re-priced on the published VTR results** (an exception to "no interim re-pricing"), and **no VTR re-run for 512×128:** its 10 builds keep the counts and Fmax of their 3 × 9-tile runs, priced with the 2 × 9 tile. | user ("I dont think the VTR results of 512x128 will change much") |
| 2026-10-27 | **The breakdowns on the results page:** (1) the area, energy and latency bars are normalized to the lowest config (the $G$ ratio, lowest = 1); (2) every part's share is the geometric mean over the family's workloads, scaled to 100 %, for FC as for attention; a part that is 0 on a workload has a geometric mean of 0, recorded as absent; (3) the critical path at four stages, GEMM, $QK^T$, softmax and PV (the controller's start in GEMM, the o-carry accumulator in the softmax); (4) below each family's figure, the geometric mean of VPR's CLBs, crossbars and memory blocks per config. | user ("normalize the lowest rather than all to 100%"; "always use geomean"; "I just need the resource count") |
| 2026-10-28 | **simulator-v2's (now `sim/`) goal is generality, not RTL exactness.** It must extend to larger workloads and other operator types and be easy to use; a 10–15 % cycle difference against the RTL is acceptable. Analytical calculation and transaction- or event-based simulation are both acceptable. The legacy simulator keeps its own rules (2026-10-14). | user ("the simulator should be as extensible as possible, and easy to use") |
| 2026-10-30 | **Azure-Lily's crossbar port is priced per bit like NL-DPE's** (16-bit words at 0.0012375 pJ/bit, 2.5× below the legacy per-word price): expected and intended. | user |
| 2026-11-02 | **The result tables name their design, old or new, in the folder and in the file name.** `dse/results/new/` the live tables, the only ones the pipeline reads and writes; `dse/results/old/` the 40-bit port's, verbatim copies of git `5287081` / `958ce53` that nothing writes (`data.py --check-old`). `dse/data.py tablePath(table, design)` is the one place that knows the layout; derived outputs stay in `results/`. | user |
| 2026-11-02 | **The workload page's final results rank by $\sqrt{ADP^{FC}\, ADP^{ATT}}$, unnormalized;** an attention head's latency is shown as three phases, fill + query tiles × cycles per query tile + drain (`experiment.md` §4.4), with no per-stage share of $T$ (the stages overlap). | user |
| 2026-11-03 | **The branch `nifa++`:** three folders `rtl/` `sim/` `dse/`; the simulator in `sim/` is the default and the legacy one stays as `sim/legacy/`; the specs stay; `CLAUDE.md` and `memory.md` short and current; every DSE result stays. | user |
| 2026-11-03 | **The ATLAS stage runs on `nifa++`:** `atlas/` is a submodule at the root (branch `nl-dpe`), the scope `docs/atlas_support.md`; the author's folder checks out `nifa++`; `main` gets no new work. | user |
| 2026-11-03 | **The NL-DPE support is a backend of our own:** model graph (atlas's frontend, Python only) → spec → RTL templates and wrappers → the complete RTL of the model, with the cost model fed from the same spec. The spec defines the numerics and our oracle is the golden: the HGQ2 bit-exact check is off for `nl_dpe`, accuracy is the oracle on the dataset (D1 resolved; a requant shift in the crossbar is a later design question, not a gate). A gemm-ip-gen per-GEMM target is not on the path. **Superseded the same night (next row): HLS stays in the flow; the numerics part stands.** | user ("we define our own backend, specs and have some wrappers to glue the frontend and HLS/RTL template") |
| 2026-11-03 | **The NL-DPE flow inside ATLAS** (corrects the row above): Keras → hls4ml (convert, plus our passes: label each node GEMM with stationary weights, DIMM, softmax, activation or other; fuse a GEMM with the activation after it into one tile when $K \le R$, so the tile's ACAM applies the activation) → each GEMM, DIMM, softmax and activation becomes an IP built from our RTL templates (a wrapper, a C++ model for csim, the black-box binding), every other node stays hls4ml C++ → HLS (Catapult or Vitis) → the complete RTL → VTR with `dpe` tiles. The numerics stay as resolved above (the spec defines them, our oracle is the golden). | user ("NL-DPE templated RTL for GEMM/DIMM/softmax/activation + soft logic in C++ --> HLS flow --> complete RTL") |
| 2026-11-03 | **The next steps and their assumptions:** steps 1 and 2 of the flow are built and checked on this machine, then the work moves to a machine with the HLS tool. The numerics are our Python oracle's, assumed right (there is no golden and no quantization flow yet), so there is no rescaling at the IP boundaries for now. The ACAM is assumed to support every activation: each one is a new form, a new case. | user ("we can do step1 and 2 then move to the HLS machine", "stick with our python oracle which is assumed to be fine", "assume ACAM support all the activatios, we can simply add few cases") |
| 2026-11-04 | **No bias in the flow:** every example is built with `use_bias=False` (`QDense`, `QMultiHeadAttention`, which then drops all four projection biases); no `QBatchNormDense` (HGQ2 refuses `use_bias=False` there, the folded batch norm lives in the bias), plain `QDense` instead; the labeling pass rejects any `Gemm` node with `has_bias` (hls4ml-gemm sets it from the bias tensor, `gemm_nodes.py`), so a biased model fails loudly. A model built this way is a valid bias-free model. Comparisons with atlas's targets run their benchmarks bias-free too. The bias options (an ACAM offset, a bias row) stay in `docs/atlas_support.md` for later. | user ("we can just assume no bias and turn the use bias always false"), agreed |
| 2026-11-04 | **Where the NL-DPE code lives: in a subfolder of each module it extends**, the way the modules already grow (hls4ml-gemm's `backends/fpga/gemm/`, gemm-ip-gen's `src/targets/<name>/`). The IP generator is a gemm-ip-gen target, `src/targets/nldpe/`, one name per crossbar size, `nldpe_<R>x<C>` (as `cmvu`, `cmvu_v2`, `cmvu_v3`). The label, fuse and type passes go in hls4ml-gemm `hls4ml/backends/fpga/nldpe/`, inside the Catapult backend's `optimize` flow and off unless `Model.NLDPE` is set. Stage A, stage B and the examples go in atlas `nldpe/` and `example/nldpe/`. The ACAM form travels in `gemm_config.json` (`acam_form`); $R \times C$ in the target's name. Outside the subfolders only the wiring listed in `docs/atlas_phase1.md` §2. Each module gets an `nl-dpe` branch, committed bottom-up (hls4ml-gemm and gemm-ip-gen, then atlas, then here). This replaces the design doc's first draft (`atlas/nl_dpe/` with its own `nl_dpe.json` and `nl_dpe_pkg/`, nothing inside the submodules), which went around atlas's slot for a new hard block. **Where the passes live, and how the form travels, superseded the same day (next row).** | user ("why not make our nl-dpe GEMM target inside the gemm-ip-gen/src/targets/nldpe? we can create sub dir in each src module or dependency module"); putting the passes in hls4ml-gemm was the agent's reading of that rule |
| 2026-11-04 | **The review's changes to the phase-1 design** (from `/arch-review` round 1; after the rewrite, `docs/atlas_phase1.md` §9 items 4–7): the passes live in atlas `nldpe/`, registered through hls4ml's public API (`register_pass`, `register_flow`) and switched on by the hls4ml config's `Flows` for an `nldpe_*` target, so hls4ml-gemm gets only a one-line build hook (`HLS4ML_EXTRA_CFLAGS` in its `build_lib.sh` template); the ACAM form travels in `gemm_config.atlas.json`, which the target reads raw. An unfused activation runs in soft logic in phase 1 (for ReLU the identity tile's bytes) and on an identity tile from phase 2, with an IP slot for `Activation` nodes. The HLS tool is Catapult (atlas's hard blocks are Catapult-only and its VTR step reads Catapult's export), so D5 is only the machine. Stage B's C++ model is a row function; the ccore class comes with stage C's wrapper. | user ("accept items 2–5") |
| 2026-11-04 | **Phase 1's goal and its reference:** phase 1 shows that the NL-DPE backend fits into atlas's flow. Our Python oracle is a simple model of NL-DPE (it leaves out the device's quantization and numerical errors) and the only reference: every check compares our own layers with each other (the C++ model and the C simulation against the oracle, later the RTL against the C++ model); nothing is compared with Keras, and accuracy is a later study. We annotate the graph atlas's `convert` makes rather than parse the model ourselves, unless a model needs something that graph lacks. Values at NL-DPE nodes are 8-bit codes with their scale ignored; an input or weights wider than 8 bits are rejected. This drops the Keras check and the references the review had added (the stock C simulation, the harness's models and golden files). | user ("the major goal here is to demostrate we can add the NL-DPE backend to the atlas flow", "the python behavior simulator/oracle is simply serve as a simple model, so we better not use the Keras results as the reference", "I agree all") |
| 2026-11-04 | **D2, the fabric:** VTR runs an auto layout on a given FPGA template that has our NL-DPE tiles: the DSE's `dse/vtr/arch/nl_dpe_<R>x<C>_auto.xml` (auto layout, `wc` tiles, the same base as atlas's templates). The template itself does not matter and is not studied; the goal is a correct run of the ATLAS flow. The sizes are those the examples use (phase 1: 64×64 and 128×64). With D2 settled, the rule "no IP code before its design doc and D2" holds nothing back. | user ("the FPGA arch just do an auto layout using a given FPGA template. we just need to run the ATLAS flow correctly dont care about the actual FPGA template used as long as it has the NL-DPE tiles we want to use") |
| 2026-11-04 | **One DPE size first, 128×64; the RTL only copied.** Phase 1 builds and checks every step at 128×64; the flow is size-generic (the size is only in the target's name), so other sizes need no code change. Our RTL is always copied from `rtl/` into each package and never rewritten without your approval, so stage C's changes (the ACAM form on `gemm_top`, the new wrapper) wait for it. The plan (`docs/atlas_phase1.md`) rewritten short: the work boundary, one table of steps with their checks, approvals and status, the tests, the experiments at 128×64. | user ("we will use the smallest DPE size 128x64 at begining. our flow does not depend on the actual DPE sizes", "we will always copy the RTL from rtl/ and never re-write RTL unless I approved", "make it precise but also concise and easy to understand") |
| 2026-11-04 | **Stage C checks each GEMM IP alone.** `rtl/` runs no ReLU today: the ACTIVATION form sits inside `dpe`, and `gemm_top` ties every tile to REGULAR. An unfused ReLU is hls4ml's C++, so it has no RTL until Catapult generates it in stage D, and a model like E2 cannot run whole in Icarus. Stage C feeds each GEMM IP the input bytes stage A saved for it and compares its output with stage A's; stage D's cosim is the first whole-model RTL check. | user ("does current RTL has the relu logics implemented? I think it is not", "yes make the plan and page changes") |
| 2026-11-05 | **Stage B is a Python/C++ hybrid co-simulation; the GEMM call is a black box with a hardware backend.** The generated HLS code runs in C (g++, no Catapult), each annotated GEMM call is offloaded to the Python simulator, and every node is compared with the oracle. The call is the HLS template and black box; its backend is the simulator now and our RTL IP later, stitched with the soft-logic RTL that HLS generates. This settles "stage B: keep or drop" (kept, in this form) and removes the C body with the value rule: no NL-DPE arithmetic in C++. Plan §4.7, decision 18. | user ("it is still required to do a Python/C++ hybrid co-simulation: offload the annoated the GEMM in C++ to python simulator and compare to the oracle. so we have the \"HLS template/blackbox\" to hardware backend. later on we just need to repalce the hardware backend to be RTL IP and stich it with generated soft logic RTL") |
| 2026-11-06 | **The minimum atlas flow.** atlas's chain is used as it is: convert (our passes inside) → write → gemm-ip-gen (our target, a gemm-ip-gen target like every GEMM target of atlas) → build. Our target trusts the graph and only writes the annotation down; what NL-DPE cannot run is refused in convert. The run of `--stage code` prints the code and compiles it; the comparison with the graph is a test. No files of ours beyond `gemm_pkg/` and three keys in `gemm_config.json`. | user ("go back the flow to as minimum and concise as possible. keep with the minimum atlas flow") |
| 2026-11-05 | **The C++ stage produces the generated HLS code; no C++ version of the simulator.** Step 5's product is the HLS code atlas generates from the annotated graph: each GEMM an annotated call to our NL-DPE IP ($[M, K, N]$, the crossbar size, the tiles, the ACAM form, so a fused activation travels in the annotation), the rest hls4ml's regular code. HLS later maps each call to our RTL IP and turns the other code into regular RTL, and the complete RTL is simulated against stage A's bytes. The simulator stays in Python (stage A). C1, a C++ model against the oracle, is withdrawn. Kept, and flagged: the small C body Catapult needs behind a black-boxed call; stage B as its optional check, to keep or to drop (open). Plan §4.7, decision 17. | user ("in the actual C++, we dont need the C++ version of NL-DPE simulator given we already have the python simulator. what we want is essentilly the actual generated HLS code with annoated GEMM and fused activation (if any) so later on ATLAS will map the GEMM to our NL-DPE RTL IP and convert other C++ codes to regular RTL and we can do the full RTL simulation") |
| 2026-11-05 | **The latency of a whole model is left for now; the stage A chain stands.** Whole-model latency (the simulator's `Schedule`, and a number for soft logic) is not built until you ask. The chain Keras → atlas's annotated graph → the fused graph with our annotations → simulator against oracle → check is what stage A runs, for the full GEMM $[M, K, N]$ with its fused activation. The comparison covers the last arrow only: both sides read the same graph, so a wrong graph gives the same wrong bytes on both. Checks A1 and A2 hold the first arrows, in the tests: plain numpy on Keras's kernels with the expected fused graph written out, and values by hand (plan §4.6). Rerun the same day: 150 tests pass, E1–E4 print the same lines as before (`work/atlas/recheck_*.log`). The plan (§4.6) and the page (version 15) say it. | user ("leave the whole-model latency for now"; "the flow: Keras --> atlas annoated graph --> fused graph with NL-DPE annoated --> NL-DPE simulator vs. Oracle --> check is valid?") |
| 2026-11-05 | **A GEMM is invoked as $[M, K, N]$; its multi-pass latency is captured.** The graph's GEMM has $M$ rows per model input, and stage A invokes it with all three numbers. One model input is $M$ passes back to back through the same crossbars, pass $m$ gives row $m$ of $Y$, and the $M$ passes cost the simulator kernel's `cycles(M)`. This narrows the review's rejection of pricing with `sim/` in phase 1: each GEMM's cycles are taken (printed, the simulator's estimate, compared with nothing), while energy, area and the latency of a whole model stay out. | user ("we are having a GEMM of [M,K,N], rather than just [K,N]. where does the M go?"; "the Keras annaotes the GEMM with M and also have the input M applied, if we dont have the M, how do we align the results and capcture the multi-pass latency?") |
| 2026-11-05 | **Stage A: the annotated graph consumed on the simulator, compared with the oracle.** The graph atlas produces must be enough to invoke NL-DPE. Stage A consumes it, and nothing else: it instantiates NL-DPE on the simulator from the graph (the simulator's GEMM kernel per `gemm` node, a crossbar per tile), preloads the weights, applies the inputs through the graph's wiring, and compares every node with the oracle, which computes the same graph. The flow only reads `sim/`, and takes only values from it (no cycles, no energy), so the review's rejection of pricing with `sim/` in phase 1 stands (narrowed the same day: the row above). | user ("I didnot see you passed the actual input value and weights to the NL-DPE oracle/simulator and compare the output against the oracle"; chose "Simulator vs oracle"; then "the stage_a.run() should instantiate the nl-dpe and pre-load the weights and apply the inputs as the annoated graph specified. so we have atlas_flow -- (annoated graph) --> nl-dpe simulator --> compare results against the oracle. this comparison ensure we can use the atlas produced graph to invoke the kernels/operators") |
| 2026-11-05 | **The plan's revision before step 4; the multi-pass GEMM.** A GEMM whose input has $M > 1$ rows per model input (a Keras Dense on $M$ rows of $K$ values; hls4ml's `gemm_m`) is our multi-pass GEMM, $X$ $M \times K$ as in `rtl/spec/gemm.md` §1 and the oracle: the flow accepts it, with one model in the tests (E4, $M = 8$). Stage A's checks compare values with computations that share no code with it (A1–A4). Each step ends with a command that prints its result, so the old step 7 (the example's front door) is folded into steps 4 and 6. Fusing changes a value by the oracle's rule; that is recorded and tested, not corrected. Another size costs one more name in gemm-ip-gen's registry (this corrects "no code change" in the row of 2026-11-04). | user ("the 8 rows of 16 numbers essentially say the M = 8 K = 16, in our NL-DPE GEMM notation we have such case and it is essentially multi-pass GEMM", "yes, apply the changes and report to me") |
| 2026-11-10 | **Restart from plain ATLAS; one functional check.** Flow v1 (steps 1–6) is archived under `work/`, not kept in the repositories, and the flow is built again from plain ATLAS. One functional check, after the IP generator: the hybrid co-simulation (the row of 2026-11-05). Stage A, the graph alone on the simulator, is dropped. Every other decision above stands. | user ("I would prefer a clean up and re-build the flow"; old code: "Discard"; checks: "Functional check only"; "just archive all the files and start from clean plain ATLAS flow") |
| 2026-11-22 | **The user's flow; two decisions reversed.** The plan is `docs/atlas_support.md`. (a) The graph check on the Python simulator is back after convert, with values against the oracle and cycles per GEMM: it reverses "stage A dropped" (2026-11-10). (b) Each GEMM of the HLS code gets a C++ model of NL-DPE for C simulation, written after the Python simulator, in ATLAS's own `ccore` class (`tensor_slice` does the same; an `ac_blackbox` of our RTL for synthesis and cosim): it reverses "no C++ version of the simulator" (2026-11-05) and replaces the hybrid co-simulation (2026-11-10). | user ("yes, confirm both changes and write the new plan") |
| 2026-11-22 | **The NL-DPE GEMM IP's design, `docs/atlas_nldpe_ip.md`, approved.** IP1: the mode reaches gemm-ip-gen through a one-line hook in hls4ml's writer (a node's `gemm_ip_annotation`) and the knob `Mode`. IP2: the flow stops after the package by `stop_after_package` in `run_atlas_flow.py`. IP3: the fused mode in RTL is preloaded by the wrapper after reset, with no change in `rtl/`. IP4: the black box takes whole rows ($8K$ bits in, $8N$ out), not bit planes. | user ("yes. go as recomemended") |
| 2026-11-22 | **NL-DPE is invoked exactly as `tensor_slice`: the target `nldpe` with the knobs `Rows` and `Cols`.** `ATLASConfig.Model: {Target: nldpe, Rows: R, Cols: C}`, through `run_atlas_flow.py --config` or a script that calls `run_atlas_flow`; the generated project has `tensor_slice`'s files and places. It replaces the target names `nldpe_<R>x<C>` (2026-11-04). One size for a model. No `--package-only` option on atlas's command. | user ("we should use the exact same way of invoking or packing"; "we dont need the --package-only option") |
| 2026-11-23 | **D4: the ATLAS work goes to `itsruthwik`'s repositories, branch `nl-dpe`.** atlas, and with it its submodules gemm-ip-gen and hls4ml-gemm (atlas's commit names theirs), each get the branch `nl-dpe`; nl-dpe-fpl's `nifa++` names atlas's commit. A new machine clones nl-dpe-fpl and switches the four repositories to their branches (`docs/atlas_support.md`, Setup). | user ("we should also push the changes to atlas a new branch \"nl-dpe\" so next time whenever I setup the repo in a new machine, I can just clone the nl-dpe-fpl and atlas then checkout both to the new branch") |
| 2026-11-25 | **The ATLAS branches are `Max`, not `nl-dpe`.** Ruthwik made `Max` in atlas; the same name in gemm-ip-gen and hls4ml-gemm, and in nl-dpe-fpl's `.gitmodules`. It replaces the name of D4 (2026-11-23); the repositories stay `itsruthwik`'s. | user ("rename to Max everywhere") |
| 2026-11-29 | **The ATLAS example in one folder; the cores named by their shape.** `atlas/example/nldpe/mlp_flow/`: `input/` (config, model, testbench data), `run.sh`/`run.py`, `out/` not in git, `output/` in git with one complete Catapult run (`hls/`, `rtl/myproject_sim.v`, `rtl/myproject_vtr.v`, `rtl/weights/`, `summary.txt`); a run without Catapult does not change `output/`. The core RTL is `gemm_<R>x<C>_<K>_<N>`, made from the shape only, one module for each shape; `M` and `MODE` are instance parameters; `WSET`, the GEMM's index in the model, selects the preload files `w<WSET>_<v>_<h>.hex`. No standalone RTL simulation in the run (your call): the RTL check is SCVerify. | user |

## Open items

1. **The streamed hand-off in `sim/kernel.py`:** `first_out` / `tail` for DIMM, Softmax and Rescale (the proposal of
   2026-10-31: DIMM `first_out` = the passes of $\lceil K/N_E \rceil$ waves + the adder tree, `tail` = latency;
   Softmax `first_out` = read + max tree + stream + the first EXP pass, `tail` = latency − read; Rescale `tail` = the
   chain of the last window), then the 54 heads re-priced to see the error move. On your go.
2. **The DIMM job's missing ~20 cycles** in `kernel.py` (the −7.9 % on ViT-B/16 and DeiT-T at C = 64).
3. **Large workloads** (the next stage): spatial (every weight resident; about 3.3–3.5k crossbars per BERT-base
   layer at 128×64 [estimate]) or a fixed device with reprogramming; area and Fmax without VTR (composed from the
   same-config builds' VPR counts, labeled estimates) or new RTL + VTR; the first target, one encoder layer of the six
   DSE models or whole models. Then `workload.py`, `evaluate.py`, and the operators a full encoder layer needs
   (LayerNorm, GELU, the residual add, the output projection; docs first).
4. **`sim/gemm.py`:** the early GEMM stub that `kernel.py`'s GEMM superseded; nothing imports it. Keep or `git rm`,
   your call. (The legacy simulator's isolation probe `probe_site/` and its broken `demo.py` were removed on
   2026-11-03, before the first commit of this branch.)
5. The published pages (claude.ai artifacts) still show `main`'s paths in two text lines; republish from
   `dse/results/*/dse_results*.html` when convenient. `dse/results/stages/pipelines.html` names `v3/simulator` in
   its footer until `dse/pipelines.py` (fixed 2026-11-03) regenerates it.
6. **ATLAS support for NL-DPE (2026-11-03): the decisions before a design doc** (`docs/atlas_support.md` §5; the
   flow, the seam and the gaps are its §1–§4).
   - (a) **D1, the numerics: resolved by your direction (2026-11-03, Decisions).** The backend's spec defines the
     numerics (`trunc8` of the exact sum, the DIMM's EXP / LOG forms), our oracle is the golden, accuracy is the
     oracle on the dataset; the HGQ2 bit-exact check is off for `nl_dpe`. For the record, the first draft's
     options: A) a requant shift in the crossbar's output stage (a change to the certified `dpe`, both twins, the
     model, the oracle); B) a wider drain and the shift in soft logic (a port change); C) the target's own model as
     its golden; D) shift-0 HGQ2 models. A stays a later design question; for now (your call, 2026-11-03 night) the
     numerics are the Python oracle's as they are, with no rescaling at the IP boundaries.
   - (b) **D2, the fabric: resolved (your call, 2026-11-04, Decisions).** An auto layout on a template with our
     NL-DPE tiles, the DSE's `dse/vtr/arch/nl_dpe_<R>x<C>_auto.xml`; the template is not studied, and the sizes are
     those the examples use. (The options were our auto layout or atlas's fixed 231 × 282 device at the common core
     area, and which configs first.)
   - (c) **D3, the order (revised for the flow of 2026-11-03 night):** phase 1 the design doc (`/arch-doc`: the
     labeling and fusion passes, the IP contract (wrapper, C++ model, binding), the stream contract, the gates),
     `make setup`, then the MLP example after `example/mlp3.py` (GEMM and GEMM + ReLU; at 128×64 three tiles) through
     steps 1–2 here and steps 3–4 where the HLS tool is; phase 2 the attention example (the DIMM and softmax IPs, a
     Softmax slot in hls4ml-gemm, and an Activation slot for the identity tile); phase 3 the transformer (residual add and LayerNorm in C++) and the cost model.
     Docs first, on `atlas/`'s `nl-dpe` branch and its submodules'. Your go on phase 1. The stages of each example
     (your outline, refined; proposed): A, the hls4ml graph after convert, annotated, run by a Python executor with
     the oracle per node (`rtl/oracle/`: `gemm_ref`, `nldpe_ref.acam_transform`, `dimm_ref`, `softmax_online_ref`)
     and numpy for the soft logic; B, the IPs' C++ models (bit-exact to the oracle) behind atlas's call signatures,
     the whole model in hls4ml's C simulation (`compile()` + `predict()`: g++ and the bundled `ac_types`, no HLS
     tool); C, each IP's RTL wrapper around our module in Icarus at 128×64 (your approval per launch, and for any RTL change); D, on the HLS
     machine, synthesis with the IPs as black boxes, C-RTL cosim, then VTR. A, B and C run here. The design doc
     for phase 1 (stages A and B of the MLP example) was `docs/atlas_phase1.md` (2026-11-04, archived 2026-11-10; the code layout revised
     the same day); its §9 lists the decisions, its §5 the steps. Reviewed the same day (`/arch-review`, round 1:
     17 findings, 15 taken, 2 rejected; the rejections in `memory.md`) and revised for it; you accepted its §10
     items 2–5 (Decisions, 2026-11-04), then gave the goal and the reference (Decisions, the same day; the doc
     revised again), then settled D2 ((b)), the size (128×64 first) and the RTL (always copied, never rewritten
     without your approval); the doc rewritten short as the plan (its §5: steps, checks, approvals, status). Steps 1
     (the test models), 2 (the annotation and its switch) and 3 (fusion and the 8-bit types) are done, 2026-11-04
     (Status); the plan was revised on 2026-11-05 before step 4 (Status, Decisions: value checks for stage A, the
     multi-pass GEMM as E4, a command per step); step 4, stage A, done the same day: the annotated graph consumed on
     the simulator, each GEMM invoked as $[M, K, N]$ with its cycles, and compared with the oracle (Status,
     Decisions); step 5, the generated HLS code with our IP target, done 2026-11-06 and trimmed the same day to
     the minimum atlas flow (Status, Decisions); step 6, stage B, the hybrid co-simulation, done the same day
     (Status). **Restarted from plain ATLAS on 2026-11-10** (Status, Decisions): steps 1–6 and the plan archived in
     `work/archive/nldpe_v1_20261110.tar.gz`. **The plan of 2026-11-22 is `docs/atlas_support.md`** (Status,
     Decisions); next, its step 1 (plain ATLAS's tiny MLP, unchanged). Step 7's Catapult and cosim passed on
     2026-11-26 (Status). Still open: the VTR stage of step 7; your go for each Icarus and VTR launch.
   - (d) **D4, git: resolved 2026-11-23** (Decisions): the branch `nl-dpe` goes to `itsruthwik`'s atlas,
     gemm-ip-gen and hls4ml-gemm; the new-machine setup is in `docs/atlas_support.md`. `make setup` done 2026-11-04 on your go: `atlas/.venv`,
     2.3 GB (Python 3.12.3, TensorFlow 2.21.0, Keras 3.15.1; hls4ml, HGQ2 and gemm-ip-gen editable from the
     submodules), exit 0, no errors, log `work/atlas/make_setup.log`.
   - (e) **The HLS tool:** steps 1–2 here, then a machine with the HLS tool (your call, 2026-11-03 night). The tool
     is Catapult (your call, 2026-11-04, Decisions); the machine is `en4230429l` (D5, 2026-11-26). Stages A–C of (c) run on the first machine.
   - (f) **The bias and the activations:** activations are resolved (your call: every activation is a new ACAM
     form, a case in `nldpe_ref.acam_transform` and `dpe_nldpe.v`, the form field widened from 2 bits; spec first,
     `rtl/spec/xbar.md`). The bias is resolved (2026-11-04, Decisions): no bias in the flow, every example
     built with `use_bias=False`, the labeling pass rejecting a biased `Gemm`. For later, if a model needs one: a
     bias row (one input row fixed at 1 holding $b$; fusion then needs $K + 1 \le R$) or a per-column offset in
     the ACAM, $f(y + b_c)$ (fusion stays at $K \le R$); in attention only Q's and the output projection's biases
     would need hardware (K's cancels in the softmax, V's folds into the output bias as $b_V W_O$).
7. **The RTL twins' header comments cite the old layout** (`v3/ip/<module>/spec.md`, `v3/ip/xbar/rtl/sim/dpe_nldpe.v`,
   `v3/tools/check_twins.py` in `rtl/{sim,vtr}/{dpe_nldpe,dpe_blackbox,gemm_top,dimm_tile_top,softmax_online_top,
   softmax_online_acc}.v`). A comment-only edit, in both twins, changes every build's circuit hash (the VTR run
   folders' names); the sweep is done and its folders are not in a clone, so it is harmless. On your go.
