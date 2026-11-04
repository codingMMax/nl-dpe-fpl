# ATLAS support for NL-DPE — the scope (2026-11-03)

Status: 2026-11-03, the scope after reading both sides; nothing designed or coded. The decisions it needs are §5
(`LEDGER.md`, Open items 6). The user's ask: ATLAS (`atlas/`, the submodule; branch `nl-dpe`) gets "the support of DPE",
i.e. an NL-DPE crossbar target in its compilation flow. This repository's `rtl/` and `sim/` stay the RTL, oracle and
simulator reference.

## 1 What ATLAS is

**The flow** (`atlas/run_atlas_flow.py`, `--config <hls4ml config>`; `atlas/docs/run_atlas_flow.md` is cited by the README
but absent):

1. **Frontend, `hls4ml-gemm/`** (a fork of hls4ml). It converts a Keras-3 / HGQ2 model (`-k3`; QKeras `-k2`, QONNX
   `--qonnx`), and every layer with `Strategy: GEMM` (Dense, Conv1D/2D via an `Im2Col` node, EinsumDense, and the
   attention einsums) becomes one canonical `Gemm` node $(M, K, N)$: A rows `[M, K]` one K-wide row per beat, B
   `[N, K]` (column-major, the default) or `[K, N]` (`SecondOperandRowMajor`), C rows `[M, N]` one per beat
   (`GEMM_IP_PATH.md`). `SplitAttentionHeads` turns $QK^\top$ / softmax / $PV$ into $H$ per-head lanes: two-operand
   GEMMs $A = Q_h$, $B = K_h$ ($M = T_q$, $K = d_k$, $N = T_k$) and $A = P_h$, $B = V_h$ ($M = T_q$, $K = T_k$,
   $N = d_v$), one softmax per head in soft logic (`GEMM_ATTENTION_TRANSFORMS.md`). `write()` emits the firmware C++,
   the packed weights (`firmware/weights/<w>_gemm_{cols,rows}.{h,dat}`, exact integer codes) and the manifest
   `gemm_config.json`, per GEMM: `gemm_m/k/n`, `type`, `interface` (stream | array), `weights_in_core` (True for
   Dense / Conv / EinsumDense, False for the attention einsums), `weight_file` + `weight_layout`, `has_bias` + `bias`
   (per column, baked into the IP), the input / weight / output / accum / bias precisions (`fixed<W,I,RND,WRAP>`
   strings), `second_operand_row_major`, `clock_period_ns`, `part`, and the target knobs from the config's
   `ATLASConfig` (`Model` / `LayerName`, `Target`, `Backend`).
2. **Backend, `gemm-ip-gen/`:** `python -m gemm_ip --target T --tool catapult|vitis --config gemm_config.atlas.json
   --output_dir gemm_pkg`. One package per GEMM: `<name>_core.v` (the RTL around the hard block), `<name>_gemm_ip.h`
   (the hls4ml-native C++ model and the `ac_blackbox` binding of the core: `.entity(<name>_core)`,
   `.outputs("c_row out_valid out_last")`, `.latency(1)`, `.start_name("en")`), `<name>_inst.cpp`, `<name>_tb.cpp`,
   `run_catapult.tcl`; per design `gemm_ip_combined.h` (the dispatch behind `nnet::gemm_stream_const_weights`,
   `gemm_stream`, `gemm_array[_const_weights]`), `integration_manifest.json`, `gemm_ip_sources.tcl`,
   `catapult_gemm_blackboxes.tcl`. A target is `src/targets/<name>/{flow,geometry,rtl,golden,package}.py` behind the
   `Target` contract (`base.py`: `geometry`, `emit_rtl`, `emit_behavioral`, `golden`, `package`, `verify`,
   `rtl_test`, `knobs`, `weight_layouts`, `sources_tcl`, `finalize`) plus an entry in `gemm_ip/registry.py`
   (`TARGETS`, `_IMPLS[(target, tool)]`, `_DEFAULT_TOOL`). Targets today: `tensor_slice` (an 8×8 int8 systolic
   block, Catapult, the reference package), `cmvu` / `cmvu_v2` / `cmvu_v3` (`cmvu_mode1`, 4 / 8 / 16 × 8, Catapult),
   `sop4` (`int_sop_accum_4`, Catapult), `mvau` (FINN's DSP58 MVU, Vitis), `generic` (soft logic, both tools).
3. **The HLS build** (Catapult or Vitis): csim, csynth, RTL cosim (SCVerify / xsim); `results.json` holds the cosim
   latency and interval measured from the VCD handshakes, the QoR rows, the verification verdicts.
4. **VTR** (`vtr/run_vtr.py`): Catapult's `concat_rtl.v` through `iverilog -E -DSYNTHESIS` (the behavioral branches
   drop), the hard block as a `(* blackbox *)` stub (`HARD_BLOCK_MODULES`, the parameter overrides commented out),
   `ARCH_BY_TARGET`, channel width 300, `clock.sdc` = `create_clock -period 0 *` (ours too), VPR's block usage
   (`RES_TOKENS`: io, clb, tensor_slice_top, memory, cmvu, dsp_top) and Fmax. `experiments/run_rf1.py` runs VPR
   again with seeds 2, 3, 4 on the same netlist (`tools/vtr_seeds.py`); `run_sweeps.py` prices area as VPR's
   "Total used logic block area" × 33,864 µm² per MWTA (our constant). `_HARDBLOCK_TARGETS` in `run_atlas_flow.py`
   picks the arch; `FLOWS` in `experiments/tools/atlas_example.py` and `run_rf1.py` name the flows.

**The fabrics** (`atlas/vtr/*.xml`): the same `k6FracN10LB_mem20K_complexDSP_customSB_22nm` base as ours, one file
per hard block, every one a **fixed layout** 231 × 282 with memory and DSP columns and the hard block's band, sized
so each fabric has about the same core area (cmvu 2,080.6 M, tensor_slice 2,127.0 M MWTA; the baseline 2,100.5 M).
Ours (`dse/vtr/arch/nl_dpe_<R>x<C>_auto.xml`, 9 files) add the `dpe` model and the `wc` tile and use
`auto_layout` (a `wc` column every 16; the grid grows to fit; area = the resource sum, `dse/docs/experiment.md` §5).

**The benchmarks** (`atlas/experiments/benchmarks/`, HGQ2, 8-bit operands, clock 2 ns, RF 1): fc (Dense 64 → 16),
conv1d, conv2d, mlp (64 → 32 → 16 → 8), cnn, attention (one head, $L = 12$, $D = 24$: Q / K / V / O projections
12 × 24 × 24, $QK^\top$ 12 × 24 × 12, $PV$ 12 × 12 × 24), transformer (an encoder block: $L = 16$, $D = 16$, 2 heads
of 8, FFN 16 → 32 → 16, residual add); every run is checked **bit-exact**: csim == cosim == the stored HGQ2 golden
(`experiments/tools/golden.py`). Hand-written RTL baselines of mlp / cnn / transformer per hard block sit in
`experiments/rtl-baseline/`. The shapes are small next to ours (FC $K$ 256–2048, $N$ 128–512; heads $d$ 16–64, $n$
32–256).

## 2 What this repository has

- **The crossbar `dpe`** (`rtl/spec/xbar.md`): int8 weights $R \times C$ preloaded; one pass = 8 input bit planes
  (`data_in` $R$ bits, `w_buf_en`, `MSB_SA_Ready`), $y = xW$ exact int32, the output form (REGULAR `trunc8(y)`,
  ACTIVATION, EXP, LOG), 8 output planes (`data_out` $C$ bits, `reg_full`, `dpe_done`); 18 cycles alone, a pass every
  10 back to back; P29 extent `ROWS_USED` / `COLS_USED`. Twins: `rtl/sim/dpe_nldpe.v` (the behavior model, the weights
  written through the hierarchy, R8) and `rtl/vtr/dpe_blackbox.v` (the port contract; VTR maps bare `dpe` instances
  onto the arch's `wc` tile, $R$ data pins in and $C$ out).
- **`gemm_top`** (`rtl/spec/gemm.md`): $Y = \mathrm{trunc8}(XW)$, $V = \lceil K/R \rceil \times H = \lceil N/C \rceil$
  tiles in lock-step, one row per pass, a bit-serial mod-256 tree over the $V$ row tiles; $M$ rows take
  $10M + 8 + L_W$ cycles. The VTR twin instantiates bare `dpe` in a generate loop (the kernel pattern).
- **`dimm_tile_top`** (`rtl/spec/dimm.md`): a two-operand product in the log domain, $C_{mn} = \sum_k
  (-1)^{s_A \oplus s_B} \mathrm{EXP}(\mathrm{trunc8}(L_A + L_B))$, LOG converters on int8 ports, `TRANS_B`, slots and
  jobs, $N_E$ EXP crossbars in slices of 16, NARROW.
- **`softmax_online_top` + `softmax_online_acc`**, **`att_ctrl` / `att_head`**: the online softmax and the head
  (`rtl/spec/softmax.md`, `rtl/spec/top.md`, `rtl/spec/architecture.md`); the DSE of `dse/docs/experiment.md` (9 configs,
  6 heads, 4 FCs).
- **The simulator** (`sim/`, the default; the RTL-exact one is `sim/legacy/`): `Core` / `CorePass` (the platform JSON, a pass's cycles and
  energy), `kernel.py` (`GEMM`, `DIMM`, `Softmax`, `Rescale`: latency, interval, energy per unit from three timing
  rules), `schedule.py` (`Schedule` of `Stage`s with `needs`: $T$, the critical path, busy, energy). General and
  easy to use, 10–15 % on cycles (`LEDGER.md` Decisions, 2026-10-28).
- **The VTR flow** (`dse/vtr/run_vtr.py`, `smoke.py`, `vtr_dse.py`): seeds 11 / 13 / 17, width 300, Parmys + ABC
  once, VPR per seed, the elaboration check (crossbars and memories = the model's).

## 3 The seam: NL-DPE as a gemm-ip-gen target

| atlas piece | NL-DPE counterpart | where |
|---|---|---|
| a target `nl_dpe`, tool catapult | `gemm_top`'s structure: $V \times H$ bare `dpe` tiles, one A row per pass, the tree; wrapped in atlas's stream protocol (`en`, `in_valid`, `out_valid`, one K-wide row in, one N-wide row out) | `gemm-ip-gen/src/targets/nl_dpe/`, `registry.py` |
| the hard-block simulation model (`tensor_slice_int8_atlas.v`, `cmvu_mode1.sv`) | `rtl/sim/dpe_nldpe.v`, shipped once per package root (`finalize`, `sources_tcl` with `-exclude true`) | package root |
| the VTR stub (`cmvu_mode1_vtr_blackbox.sv`) | `rtl/vtr/dpe_blackbox.v`; `HARD_BLOCK_MODULES` += `dpe`; `_vtr_inputs` collects it | `vtr/run_vtr.py`, `run_atlas_flow.py` |
| the arch XML per hard block (`ARCH_BY_TARGET`, `RES_TOKENS`) | `dse/vtr/arch/nl_dpe_<R>x<C>_auto.xml` (§5 D2: one per config; the `wc` token) | `atlas/vtr/` |
| the baked weights (a ROM in the core) | the crossbar cells: preloaded configuration. Simulation: an `ifndef SYNTHESIS` `$readmemh` into each `dpe`'s `weights` and `mode_q` (never the strobe, R8); VTR: nothing (the block is the configuration) | the generated core |
| the knobs (`KFold` / `NFold`, `MFold` ...) | the config $R \times C$ selects the fabric; $V$, $H$ derive from $K$, $N$; `ROWS_USED` / `COLS_USED` from $K$, $N$ (P29); for a DIMM layer $N_E$ | `Target.knobs`, `ATLASConfig` |
| the C++ model (`<name>_gemm_ip.h`) | the crossbar's integer math (`sim/core.py` `Core.run`, the oracle `rtl/oracle/nldpe_ref.py`) in the wrapper's RUN loop; bit-exact with the RTL for SCVerify | the generated header |
| the timing model (`atlas/gemm-ip-gen/docs/wrapper_timing_model.md`) | the pass rule: first out at `drain_start` + $L_W$, interval 10 cycles per row | `geometry.py` |
| the golden (`golden.py`, `atlas_example.compare_log`) | §4 D1 | |
| the two-operand GEMMs ($QK^\top$, $PV$, `weights_in_core` False, B streamed per frame) | the DIMM (a second target, or a mode of `nl_dpe`): B into the slots, a job per frame | later |
| the cost model (`results.json` cosim latency) | `sim/`'s `GEMM` / `DIMM` kernels fed from the manifest; the stages into a `Schedule` | later |

The runner side is small: `_HARDBLOCK_TARGETS`, `ARCH_BY_TARGET` / `RES_TOKENS` / `HARD_BLOCK_MODULES`, `FLOWS`
(`catapult-nldpe`), a `CATAPULT_NLDPE_CONFIG` per benchmark.

## 4 The gaps

1. **Numerics (blocking).** ATLAS accepts a target only bit-exact against the HGQ2 golden: an int32 accumulate,
   then the layer's requantization, a right shift by in_frac + w_frac − out_frac with RND / TRN rounding and WRAP
   overflow into an 8-bit output (the attention benchmark: inputs and weights `fixed<8,1>`, $Q$ `fixed<8,6>`: a
   shift of 12). The `dpe` output stage is the ACAM form then `trunc8`: the **low** byte of the exact sum, no shift
   (`rtl/spec/xbar.md` §1, v2's certified numeric contract). So a weight-stationary NL-DPE GEMM equals the golden
   only when the shift is 0 (out_frac = in_frac + w_frac), which holds for no benchmark layer; and the DIMM's product
   uses the integer EXP / LOG forms, a structural stand-in that is a matmul only with the real exp and log
   (`rtl/spec/architecture.md` §2.2), so it matches no golden at all.
2. **Two-operand GEMMs and the softmax.** $QK^\top$ and $PV$ are the DIMM, with its own ports (slots, jobs,
   `TRANS_B`); atlas streams B per frame as beats. The online softmax and its accumulator have no atlas
   counterpart: hls4ml keeps the softmax in soft logic (a table kernel per head), so a first NL-DPE attention in
   atlas is projections + DIMMs + hls4ml's softmax, not `att_head`.
3. **The fabric.** Ours is auto-layout, resource-sum area; atlas compares fabrics of equal core area on a fixed
   device ("fits" is a result). The `wc` tile is 6–36 cells (`dse/docs/experiment.md` §5.1); a band of them replaces the
   hard-block band.
4. **Weights.** A `dpe` holds one $R \times C$ block; a layer with $K > R$ or $N > C$ needs $VH$ blocks, a layer with
   $K \le R$ leaves $1 - K N / (R C)$ of the cells idle (fc 64 → 16 on 512×256: 0.8 %). The atlas benchmarks are
   small; the paper's point is the larger shapes.
5. **Tools.** Catapult, Questa and Vitis are not on this machine; iverilog, yosys, verilator and VTR
   (`/mnt/vault0/jiajunh5/vtr-verilog-to-routing`) are. The target's packages, gemm-ip-gen's RTL tests
   (`Target.rtl_test`, Icarus) and VTR run here; csim / csynth / cosim run where atlas's author runs them. No
   `atlas/.venv` yet (`make setup` installs Keras-3 / TensorFlow; your go).
6. **Clock.** atlas's HLS clock is 2 ns; our crossbar block's own limit is 2.14 ns pin to pin (450 MHz) and the
   heads run at 70–130 MHz. VTR reports Fmax with an unconstrained clock on both sides, so the comparison holds; the
   HLS schedule needs the blackbox's delay declared (`_blackbox_delay_ns`).

## 5 Decisions (yours) and the proposed order

- **D1, the numerics.** A) a requant shift in the crossbar's output stage before `trunc8` (a `shift_amount` as
  tensor_slice has; a change to the certified `dpe`, both twins, the model, the oracle; the arch pins unchanged if
  it is a parameter, +4 pins if a port): every 8-bit weight-stationary layer becomes exact. B) more than 8 output
  bits per column drained, the shift and the rounding in the wrapper's soft logic (a port change, a wider tile).
  C) the target's golden is its own behavioral model (gemm-ip-gen's per-target `golden.py` already works so for
  the IP tests), `atlas_example`'s HGQ2 comparison off for `nl_dpe`: area, latency and energy, no accuracy claim.
  D) HGQ2 models with shift-0 quantizers for the NL-DPE runs. For the attention core, C is the only option short
  of a DIMM redesign. Recommended: A for the weight-stationary target, C for the DIMM.
- **D2, the fabric.** Auto layout (ours) or atlas's fixed device at the common core area; which configs first
  (128×64, the attention front; 512×256 and 512×128, FC's; or all 9).
- **D3, the order.** Phase 1: the weight-stationary `nl_dpe` target (fc, mlp, conv via im2col, the projections
  of attention / transformer), the fabric, the runner hooks; gates: gemm-ip-gen's Icarus tests against our oracle
  (`rtl/oracle/nldpe_ref.py`, `gemm_ref.py`), a VTR run here with the crossbar count == $VH$ per layer. Phase 2: the
  DIMM two-operand target, so the attention and transformer benchmarks run end to end on NL-DPE with hls4ml's
  softmax. Phase 3: `sim/`'s kernels fed from the manifest beside VTR's numbers (the cost model of the
  compiled design). Every phase is docs first, on the `nl-dpe` branch of `atlas/`.
- **D4, git.** The submodule records `f0bc14f` (atlas `main`) on branch `nl-dpe`, which exists only locally until
  you push it (`! git -C atlas push -u origin nl-dpe`, if you have write access to `itsruthwik/atlas`; else a fork
  and a new `url` in `.gitmodules`). `.gitmodules` and the gitlink are committed on this branch (`nifa++`).

## 6 Setup record (2026-11-03)

First added on `main` the same day, undone there, and added again on `nifa++` with the same commands and the
same result.

- `git submodule add git@github.com:itsruthwik/atlas.git atlas` (gitlink `f0bc14f`, `v0.1-33-gf0bc14f`;
  `.gitmodules`: `url`, `branch = nl-dpe` via `git submodule set-branch`); in `atlas/`: `git switch -c nl-dpe`.
- `gemm-ip-gen` is a private repository: its HTTPS URL in `atlas/.gitmodules` fails without credentials, and
  `git submodule update --init --recursive` then aborts after cloning HGQ2 and hls4ml-gemm without checking them
  out. The fix, local only (`.git/modules/atlas/config`, not versioned; needed again on a fresh clone):
  `git -C atlas config submodule.gemm-ip-gen.url git@github.com:itsruthwik/gemm-ip-gen.git`, then the update
  again. State: HGQ2 `39997df`, gemm-ip-gen `5c16690`, hls4ml-gemm `c002b0b` (all `origin/atlas`), with
  hls4ml-gemm's nested `example-models`, `contrib/Coyote` (+ `network`) and `templates/catapult/ac_*` submodules.
- A fresh clone of this repository needs the same override before the nested update:

  ```
  git submodule update --init atlas
  git -C atlas config submodule.gemm-ip-gen.url git@github.com:itsruthwik/gemm-ip-gen.git
  git -C atlas submodule update --init --recursive
  ```
