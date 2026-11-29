# ATLAS support for NL-DPE — the plan

Status: 2026-11-26. Steps 1 to 6 are done. Of step 7, Catapult and the SCVerify cosim are done (the cosim equals the
C simulation); VTR waits for the user's go. The code is committed on the
`Max` branches of `atlas/`, `atlas/gemm-ip-gen` and `atlas/hls4ml-gemm`. The IP's design is
`docs/atlas_nldpe_ip.md`; the history, the decisions and the commits are in `LEDGER.md`.

## Goal

A correct run of the ATLAS flow with NL-DPE in it: a Keras model and the crossbar size $R \times C$ go in; the HLS
code with our NL-DPE IPs comes out, checked at the graph, in C++ and in RTL. First size 128×64; the flow is
size-generic. First operators: GEMM (mode `identity`) and GEMM fused with ReLU (mode `relu`).

## The flow

| stage | tool | in | out | check |
|---|---|---|---|---|
| 1 Convert | hls4ml `convert` + our passes | the Keras model; $R \times C$ from the knobs `Rows` and `Cols` of the target `nldpe` | the annotated graph: each GEMM with $[M, K, N]$, its tiles, its mode, 8-bit codes; a GEMM and the ReLU after it fused into one node when $K \le R$ | the graph printed |
| 2 Graph check | `atlas/nldpe/graph_check.py` on `sim/` (Python) | the annotated graph, its weights, 8 model inputs | per GEMM: the values of `Core.program(W, mode)` / `Core.run(x)` on each tile, and the cycles of `GEMM(core, K, N, mode).cycles(M)` | values equal to the oracle (`rtl/oracle/`); cycles printed |
| 3 Write | hls4ml `write`, unchanged | the annotated graph | the firmware C++: each GEMM the call `nnet::gemm_stream_const_weights<in, out, config>(...)`, the rest regular hls4ml code; the weights; `gemm_config.json` with each GEMM's mode | — |
| 4 IP generator | gemm-ip-gen, our target `nldpe` | `gemm_config.json` | per GEMM, `gemm_pkg/gemm_<R>x<C>_<K>_<N>_w<WSET>.h`: the class `..._ccore`, whose `run()` is our C++ model of NL-DPE in C simulation and an `ac_blackbox()` of the core `gemm_<R>x<C>_<K>_<N>` in synthesis (one module for each shape, with the instance parameters `M`, `MODE`, `WSET`); the core RTL around `gemm_top` | the C simulation of the whole model (g++): each GEMM and the model output equal to stage 2; Icarus: each core equal to stage 2 |
| 5 HLS | Catapult `build`: csim, synthesis, SCVerify cosim | the firmware and `gemm_pkg/` | the complete RTL, our core RTL inside each black box | cosim equal to csim (needs Catapult and Questa) |
| 6 VTR | VTR, auto layout | the RTL | Fmax, area | the crossbar count equal to the graph's |

Stages 3 and 5 are ATLAS's own. Stage 4 follows ATLAS's own hard-block targets: `tensor_slice` writes the same
`ccore` class, a C++ model for csim and its RTL for synthesis and cosim.

### How the flow is invoked

As `tensor_slice` is. The target is the plain name `nldpe` in gemm-ip-gen's registry; the crossbar size is its
knobs, required, one size for a model:

```yaml
ATLASConfig:
  Model:
    Target: nldpe
    Rows: 128
    Cols: 64
```

- The command with a config file: `cd atlas && .venv/bin/python run_atlas_flow.py --config
  example/configs/nldpe/mlp/config-files/mlp_nldpe_catapult_config.yml`. On a machine without Catapult it stops at the
  build step ("Catapult HLS installation not found"), after convert, write and gemm-ip-gen.
- An example script that calls `run_atlas_flow(model, out_dir, hls_config, atlas_config, ...)`:
  `example/nldpe/mlp.py [--R 128 --C 64 --M 1] [--check | --csim | --rtl] [--out-dir <folder>]`. `--check` adds
  stage 2; `--csim` runs through stage 4 and adds the C simulation check; `--rtl` adds the RTL check in Icarus.
- The example in one folder: `atlas/example/nldpe/mlp_flow/`, run by `./run.sh`. `input/` holds all that the flow
  gets: `config.yml`, the model and the testbench data. `run.py` gives the config to `run_atlas_flow.py --config`,
  writes the raw project to `out/` (not in git), and writes `output/` (in git): the HLS C++ (`hls/`), the complete
  design in one file for simulation and one for VTR (`rtl/myproject_sim.v`, `rtl/myproject_vtr.v`, with
  `rtl/weights/`), and `summary.txt` with the checks. At the end it lists each file of the run with its folder.
  Without Catapult it prints `[ERROR] No Catapult backend found on this machine`, stops after gemm-ip-gen, lists the
  files in `out/project/` and does not change `output/`. The folder's `README.md` describes each part.

`run_atlas_flow.py` loads our passes before convert when the target is `nldpe`; no other target has a graph pass.
The generated project has the files and places of `tensor_slice`'s. Runs: `ATLAS_TF_LOG`, `TMPDIR` under `work/`
and `PYTHONDONTWRITEBYTECODE=1`; with no `--out-dir`, a run goes to `atlas/outputs/` (ignored by git).

### Stage 1: the tiling and the fusion

- **One node per GEMM.** A GEMM stays one node and one IP call, as `gemm_top` holds all its crossbars; the tiling is
  an annotation on the node.
- **The tiles.** $K$ is cut into $V = \lceil K/R \rceil$ row tiles, rows $[iR, \min((i+1)R, K))$; $N$ into
  $H = \lceil N/C \rceil$ column tiles, columns $[jC, \min((j+1)C, N))$. The last tile of each can be partial.
  Crossbar $(i, j)$ holds $W$ on row tile $i$ and column tile $j$; the GEMM takes $V \times H$ crossbars. With
  $V > 1$, the $V$ row tiles' 8-bit outputs add modulo 256, as `gemm_top`'s tree does, and the sum is
  $\mathrm{trunc8}(XW)$.
- **$M > 1$.** A Dense on $M$ rows of one model input is one `Gemm` with `gemm_m` $= M$: our multi-pass GEMM
  $[M, K, N]$, $M$ passes through the same crossbars. The tiles and the fusion do not depend on $M$.
- **The fusion.** A ReLU fuses into the GEMM before it when $V = 1$ ($K \le R$) and the ReLU is that GEMM's only
  reader. The GEMM takes the mode `relu` and the ReLU node goes; each of the $H$ column tiles' ACAMs applies it. With
  $V > 1$ an ACAM sees only a partial sum, so the GEMM keeps the mode `identity` and the ReLU stays in soft logic.
- **The node's attributes.** `nldpe_mkn` $[M, K, N]$, `nldpe_k_tiles` and `nldpe_n_tiles` (the row and column
  ranges), `nldpe_mode` (`identity` or `relu`), `nldpe_fused` (the ReLU's name or none), `gemm_ip_annotation` (the
  mode, for the manifest). The output of a GEMM and of a soft-logic ReLU after it is a signed 8-bit code.
- **Rejected.** A bias; weights or a GEMM input wider than a signed 8-bit code; a GEMM of two moving operands
  (DIMM); a `Mode`, a second target or a second size in `ATLASConfig`.

## Decisions in force

The user's; do not re-raise.

- **Reference.** Our oracle is the only reference; nothing is compared with Keras or HGQ2.
- **ATLAS.** Its chain is used as it is: convert, write, gemm-ip-gen, build. Our IP is a gemm-ip-gen target, never a
  bypass, invoked exactly as `tensor_slice` is: the target `nldpe` with the knobs `Rows` and `Cols`. Our code goes in
  a subfolder of each module it extends; the passes go through hls4ml's public API and the config's `Flows`.
- **Graph.** atlas's graph is annotated, with 8-bit codes at NL-DPE nodes. A GEMM with $M > 1$ rows is our
  multi-pass GEMM, invoked as $[M, K, N]$. No bias.
- **Fusion.** A GEMM and its activation are fused when $K \le R$. An unfused activation runs in soft logic, later on
  a tile with identity weights.
- **Checks before HLS.** The graph check on the Python simulator, with values against the oracle and cycles per
  GEMM. Then the C simulation of the generated code, with a C++ model of NL-DPE behind each GEMM call. Then each
  core's RTL in Icarus.
- **RTL.** Our RTL is copied from `rtl/` and never rewritten without the user's approval.
- **Tools.** HLS is Catapult; VTR runs an auto layout on `dse/vtr/arch/nl_dpe_<R>x<C>_auto.xml`.
- **Steps.** Each step waits for the user's go and ends with a command that prints its result. The latency of a
  whole model is left out; cycles are per GEMM.

## Steps

| step | work | check (the command prints) | status |
|---|---|---|---|
| 1 | Plain ATLAS's tiny MLP on `tensor_slice`, unchanged, through convert, write and gemm-ip-gen | the driver's stage lines and its stop at build; one C simulation here (g++) | done |
| 2 | Stage 1: `atlas/nldpe/passes.py`, `models.py`; the example MLP 96 → 160 → 48 → 10 (`atlas/example/nldpe/mlp.py`): at 128×64, tiles 1×3 with the ReLU fused, 2×1 with the ReLU in soft logic, 1×1 | the annotated graph; `nldpe/test_passes.py` | done |
| 3 | Stage 2: `atlas/nldpe/graph_check.py` (`--check`) | per GEMM: the weights and inputs, the simulator's values against the oracle (0 differ), the cycles; `nldpe/test_graph_check.py` | done |
| 4 | The IP design doc, `docs/atlas_nldpe_ip.md` | the user's approval | approved |
| 5 | Stage 4, C++: gemm-ip-gen `src/targets/nldpe/`; `atlas/nldpe/csim_check.py` (`--csim`) | per GEMM and for the model output: the C simulation against stage 2 (0 differ); `nldpe/test_csim.py` | done |
| 6 | Stage 4, RTL: gemm-ip-gen `src/targets/nldpe/rtl.py` (the core `gemm_<R>x<C>_<K>_<N>.v` around `gemm_top` copied from `rtl/`); `atlas/nldpe/rtl_check.py` (`--rtl`), Icarus at 128×64 | per GEMM: the core's rows against stage 2 (0 differ), the latency measured, the VTR core's crossbar count; `nldpe/test_rtl.py` | done |
| 7 | Stages 5 and 6: Catapult, SCVerify cosim, VTR | cosim equal to csim; the crossbar count | Catapult and cosim done 2026-11-26 (csim equal to the oracle on 8 inputs; SCVerify: 0 errors in 8 frames); VTR waits for the user's go |

Tests (no pytest in `atlas/.venv`): `cd atlas && .venv/bin/python -m nldpe.test_passes --out-dir <work folder>`,
and the same for `nldpe.test_graph_check`, `nldpe.test_csim` and `nldpe.test_rtl`.

## Open points

- **The machines.** Catapult (Ultra 2026.1_1) and Questa (2025.3_2) are on `en4230429l`, with g++ and iverilog; yosys
  and VTR are not there. The first machine has iverilog, yosys and VTR, and no Catapult. On `en4230429l` the 3 tests
  of `nldpe.test_rtl` that count crossbars with yosys cannot run; the other 10 pass.
- **Stage 5, how it runs (step 7).** `work/atlas/cosim/make_tb.py` saves the example MLP, writes the graph check's 8
  model inputs as `InputData` and the oracle's outputs as `OutputPredictions`, and writes a config with absolute
  paths. Then `run_atlas_flow.py --config <that yml> --no-vtr`, with Catapult's `MGC_HOME`, `PATH` and
  `LD_LIBRARY_PATH` set. The script is in `work/`, not in the repository yet.
- **VTR (step 7).** Not run. It waits for the user's go, on a machine with VTR.
- **The cycles.** Stage 2 gives the simulator's estimate (its target is 10–15 % of the RTL's cycles): a latency of
  18 or 19. A core's RTL measures 20 or 21 calls in Icarus, 2 more for its row register and its output register; $M$
  rows take $10(M - 1)$ more. The whole example MLP at 128×64, measured in step 7's cosim at a 3 ns clock (run
  `work/atlas/cosim/run2.log`): 71 cycles for one input, a new input every 26 cycles, 8 inputs in 253 cycles.
- **The secondary check of ATLAS.** ATLAS compares two result logs after the cosim, and the testbench writes the C
  outputs in both. SCVerify's comparison of the RTL with the C run is the check that counts.

## Setup on a new machine

The work is on four branches: `nifa++` of `github.com/codingMMax/nl-dpe-fpl`, and `Max` of
`github.com/itsruthwik/atlas`, `gemm-ip-gen` and `hls4ml-gemm`. Each commit names the commits below it (nl-dpe-fpl
names atlas's, atlas names the two submodules'), so all four branches must be on GitHub. gemm-ip-gen is private: its
URL must be SSH before the nested update.

```
git clone git@github.com:codingMMax/nl-dpe-fpl.git && cd nl-dpe-fpl
git switch nifa++
git submodule update --init atlas
git -C atlas config submodule.gemm-ip-gen.url git@github.com:itsruthwik/gemm-ip-gen.git
git -C atlas submodule update --init --recursive
for r in atlas atlas/gemm-ip-gen atlas/hls4ml-gemm; do git -C $r switch Max; done
cd atlas && make setup
```

The `switch` lines put each repository on its branch, at the commit that the repository above names. `make setup`
makes `atlas/.venv` (Python 3.12, TensorFlow, Keras 3; HGQ2, hls4ml-gemm and gemm-ip-gen editable); give it
`PIP_CACHE_DIR` and `TMPDIR` under `work/`. The check of the whole flow (it needs g++, iverilog and yosys):
`.venv/bin/python example/nldpe/mlp.py --rtl --out-dir ../work/atlas/mlp`.

To push new work, push bottom-up: hls4ml-gemm and gemm-ip-gen, then atlas, then nl-dpe-fpl. A push needs the
SSH URL in each repository (`git remote set-url origin git@github.com:itsruthwik/<name>.git`); hls4ml-gemm and HGQ2
clone by HTTPS. On this machine
`atlas/.venv` exists; rebuild it only on the user's go. atlas's `.gitignore` has `configs*`: new files under
`example/configs/nldpe/` need `git add -f`.
