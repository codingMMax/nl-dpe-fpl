# The NL-DPE GEMM IP for ATLAS — design

Status: 2026-11-29, approved by the user. The C++ side and the core RTL are built, checked and committed (steps 5
and 6 of `docs/atlas_support.md`). Catapult and its cosim passed on 2026-11-26 (step 7); VTR is not run yet.

## 1 Overview

Our gemm-ip-gen target `nldpe` (`gemm-ip-gen/src/targets/nldpe/`) makes, for each GEMM of the annotated graph, the
package ATLAS's own hard-block targets make (`tensor_slice` is the model): a C++ class `<I>_ccore` whose `run()`
carries `#pragma hls_design interface ccore blackbox`. In C simulation its body is our C++ model of NL-DPE; in
synthesis it is an `ac_blackbox()` that names our core RTL, a wrapper around `gemm_top` copied from `rtl/`. The core RTL
is named by its shape only: the module `gemm_<R>x<C>_<K>_<N>` (`gemm_128x64_96_160`), in the file of the same name.
`<I>` = `gemm_<R>x<C>_<K>_<N>_w<WSET>` names the GEMM's header, class and stream entry: the core and the weight set,
because two GEMMs of one shape have one core and different weights (`gemm_128x64_96_160_w0`). No file name and no
C++ name holds the layer name; the manifest maps each layer to its `<I>`.

- **Scope.** A GEMM with weights in the core ($W$ $K \times N$, int8), $M \ge 1$ rows per model input, no bias, mode
  `identity` or `relu` (a fused ReLU, $K \le R$ only), `io_stream`. Not in scope: two moving operands (DIMM), the
  `io_parallel` entry, a bias, other ACAM forms.
- **Size.** $R$ and $C$ are the target's knobs `Rows` and `Cols` (`ATLASConfig.Model`, required, one size for a
  model). Every size is the same code; 128×64 is the first.
- **The boundary is one whole row.** $K$ input bytes go in and $N$ output bytes come out. The bit planes, the tiles
  and the modulo-256 tree stay inside our RTL, where `gemm_top` has them; no hard-block logic is in the HLS code.

## 2 Interfaces

### 2.1 What reaches gemm-ip-gen

hls4ml's writer puts one item per GEMM in `gemm_config.json`; run_atlas_flow adds `target` and the target's knobs
(`gemm_config.atlas.json`); gemm-ip-gen's CLI hands `package()` a fixed key set plus every key the target declares
as a knob.

| key | from | our use |
|---|---|---|
| `name`, `gemm_m/k/n` | writer | $L$, $[M, K, N]$ |
| `weights_in_core`, `has_bias` | writer | must be true, false |
| `weight_file`, `weight_layout` | writer | the `.dat` of $W$, `column_major`; the CLI loads it as `weight_matrix` $[K][N]$ |
| `interface`, `clock_period_ns` | writer | `stream`; the black box's delay budget |
| `nldpe_mode` | our fusion pass: the node's `gemm_ip_annotation`, which the writer copies into the item | `identity` or `relu` (the knob `Mode`) |
| `target`, `nldpe_rows`, `nldpe_cols` | run_atlas_flow, from `ATLASConfig.Model` (`Target: nldpe`, the knobs `Rows`, `Cols`) | $R$, $C$ |

**Invariants.** One item per GEMM. One size for all items. `nldpe_mode = relu` only if $K \le R$. ATLASConfig never
sets `Mode`: `nldpe.passes.configure` rejects it, so the pass is the mode's only source. No knob has a default, so
run_atlas_flow's knob merge never overwrites a manifest value. gemm-ip-gen's shared normalization keeps a fixed key
list, so the target's `normalize_config` reads its three keys from the raw manifest.

### 2.2 The ccore call

`run()` is called once per clock in which the HLS design is not stalled (Catapult: `.latency(1)`, `.has_state(true)`,
the start signal `en`, as `tensor_slice`).

| port | width | dir | meaning |
|---|---|---|---|
| `a_row` | $8K$ | in | one input row: byte $k$ (bits $8k+7 \ldots 8k$) = $x_k$, two's complement |
| `in_valid` | 1 | in | `a_row` holds a row in this call |
| `c_row` | $8N$ | out | one output row: byte $n$ = $y_n$ |
| `out_valid` | 1 | out | `c_row` holds a row in this call (a pulse) |
| `out_last` | 1 | out | the row is row $M - 1$ of its model input |

An input code is the value's raw bits with the binary point ignored, sign-extended to 8 bits.

**Invariants.** (I1) Two `in_valid` calls are at least `INTERVAL` = 10 calls apart: one crossbar pass per row
(`rtl/spec/gemm.md` §5); the core has no back-pressure. (I2) Each `in_valid` gives exactly one `out_valid`, in order;
with a call in every clock it comes `CORE_LAT` calls later. (I3) `out_last` rises on every $M$-th row. (I4) `c_row`
equals the oracle's bytes for that row.

### 2.3 The core RTL `gemm_<R>x<C>_<K>_<N>`

The ports of §2.2 plus `clk`, `rst` (synchronous, active high) and `en`, as `tensor_slice`'s core. The generator
bakes the shape: `K, N, R, C` and the pass extents `ROWS_USED` and `COLS_USED`. Three integer parameters come from each
instance: `M` (the rows of one model input; it drives `out_last`), `MODE` (0 identity, 1 relu) and `WSET` (the GEMM's
index in the model, 0 for the first; it selects the preload files, §5). The C++ class gives them to Catapult with
`ac_blackbox().parameter(...)`, and Catapult writes them on the instance. Two GEMMs of one shape share one module.
The class names the core's file by its absolute path (`.verilog_files`): Catapult reads that name relative to the
header's folder, and every GEMM of a shape gives the same text.

`en` is the call: the core takes `a_row` / `in_valid` and changes `c_row` / `out_valid` / `out_last` only in a clock
with `en` high. Between calls its outputs hold.

## 3 The package

| file | content |
|---|---|
| `<I>.h` | an annotation comment ($[M, K, N]$, $V \times H$, mode); `<I>_ccore` (the C++ model, §4; the `ac_blackbox` under `__SYNTHESIS__ && BLACKBOX_FLOW`); the stream entry `<I>_stream_const_weights` |
| `gemm_ip_combined.h` | `nnet::gemm_stream_const_weights` dispatched on `CONFIG_T::gemm_ip_id`, as `tensor_slice` |
| `integration_manifest.json` | per GEMM: the layer name, `header` (`<I>.h`), `ccore`, entity, `parameters`, $[M, K, N]$, $R$, $C$, $V$, $H$, mode, `predicted_cycles` |
| `rtl_sim/gemm_<R>x<C>_<K>_<N>.v` | the simulation core (§5), one file for each shape |
| `rtl_vtr/gemm_<R>x<C>_<K>_<N>.v` | the VTR core: the same module name, ports, parameters and logic, no preload |
| `rtl_sim/gemm_<R>x<C>_<K>_<N>_tb.v` | the core's testbench for Icarus (§7) |
| `weights/w<WSET>_<v>_<h>.hex` | one preload file per crossbar ($R \cdot C$ bytes, row-major, zero beyond $K$ and $N$) |
| `rtl_sim/gemm_top.v`, `rtl_sim/dpe_nldpe.v`; `rtl_vtr/gemm_top.v`, `rtl_vtr/dpe_blackbox.v` | copied byte for byte from `rtl/sim/` and `rtl/vtr/` |
| `gemm_ip_sources.tcl`, `catapult_gemm_blackboxes.tcl` | add `rtl_sim/`'s twins and the simulation cores to Catapult (`-exclude`), each file once |

The stream entry reads $M$ rows from `a_stream` (each beat $K$ codes) and calls `run()` with row $m$ at call $10m$;
it writes each `out_valid` row to `res_stream` (each beat $N$ codes). It runs $10(M - 1) + $ `CORE_LAT` $+ 1$ calls.

## 4 The C++ model

The body of `run()` in C simulation; it follows the Python simulator (`sim/core.py`, `Core.run`) and the oracle.

1. $W$ is a constant ROM in the header (`signed char`, $[K][N]$), baked from `weight_matrix`; the mode is a constant.
2. On `in_valid`: for each column $n$ and each row tile $v$ ($V = \lceil K/R \rceil$, rows $[vR, \min((v+1)R, K))$):
   $s_v = \sum_k W_{kn} x_k$ (int32, exact); $y_v = \mathrm{trunc8}(f(s_v))$ with $f$ the identity or
   $\max(\cdot, 0)$; then $y_n = (\sum_v y_v) \bmod 256$ as a signed byte. `Core.run` sums the 8 bit planes with
   the MSB plane negative; the integers are the same.
3. The row goes into a slot with its release call $t + $ `CORE_LAT`. At most $\lceil$ `CORE_LAT` $/10 \rceil$ rows
   are in flight: that many slots plus one, no allocation. A row that comes less than 10 calls after the one
   before stops the run (I1).
4. Each call: if the oldest slot's release call is now, drive `c_row`, `out_valid` = 1 and `out_last`.

`CORE_LAT` $= 19 + L_W$, $L_W = \lceil \log_2 V \rceil + 1$: the burst starts one call after `in_valid`; `gemm_top`
gives the last output word $17 + L_W$ clocks later (`rtl/spec/gemm.md` §5); the core's output register adds one. So
20 for $V = 1$, 21 for $V = 2$, 22 for $V = 3$: Icarus measures these values on the core. The Python simulator's
GEMM kernel gives 18 and 19: the core adds its row register and its output register.

## 5 The core RTL

`gemm_top` and `dpe` are instantiated, never copied into the core and never changed.

- **Row in.** On a call with `in_valid`, the row goes into byte registers. For the next 8 clocks, plane $b$ is bit 0
  of each byte, and each byte shifts right by one: a shift register, with no variable part-select (`lint_rtl.py`).
  Byte $i$ drives `act_in[i]`: lane $v$ is the bytes $vR \ldots vR + $ `ROWS_USED` $- 1$. `act_en` is high for the 8
  clocks. (I1) keeps `MSB_SA_Ready` high at each burst.
- **Row out.** Per column, a shift register keeps 7 planes of `data_out`. With plane 7 the whole row goes into a
  queue.
- **The queue and `en`.** A crossbar pass cannot stop, so `gemm_top` runs in every clock, also while the HLS design
  is stalled (`en` low). A row that completes waits in a queue of `QD` $= \lceil$ `CORE_LAT` $/10 \rceil$ rows, which
  is the largest number of rows in flight, so a stall of any length loses no row. On each call the oldest row goes
  to `c_row` with `out_valid`; a row counter modulo $M$ drives `out_last`. The cost is about $(QD + 2) \cdot 8N$
  flip-flops for the planes, the queue and `c_row`, plus $8K$ for the input row. `tensor_slice` freezes its hard block on `en`
  low; a crossbar cannot, so the queue takes that place.
- **Weights and mode (R8).** The simulation core preloads through the hierarchy
  `u_gemm.gen_v[v].gen_h[h].u_dpe`, as the `rtl/` testbenches do. An `initial` block makes the name of each
  crossbar's file, `<WDIR>/w<WSET>_<v>_<h>.hex`, with `$sformat`, and loads the crossbar's `weights` from it with
  `$readmemh`. `WDIR` is the package's `weights/` folder by its absolute path, written into the module when
  gemm-ip-gen writes the package: Icarus and SCVerify's Questa run in different folders, and both find the files. A
  package is not moved after it is written. Each time `rst` falls, the core sets each crossbar's `mode_q` to `MODE`
  (ACTIVATION for `relu`): `dpe` clears `mode_q` on reset and latches `nl_dpe_control` only on a weight strobe, which
  never comes. So `gemm_top`'s tie to REGULAR stays. A fused ReLU needs one row tile: the simulation core stops the
  simulation if `MODE` is 1 and $V > 1$. The VTR core has no preload: the weights and the mode are configuration of
  the hard block, as in the DSE builds; it takes `MODE` and `WSET` and does not use them.

## 6 Changes in ATLAS's own files

Each on the repository's `Max` branch; all other code is ours. With them, plain ATLAS's `tensor_slice` example
gives the same manifest, firmware and package as before, byte for byte.

| file | change | lines |
|---|---|---|
| gemm-ip-gen `src/gemm_ip/registry.py` | the name `nldpe` in `TARGETS`, `_IMPLS` and `_DEFAULT_TOOL`, as every other target | 4 |
| hls4ml-gemm `writer/catapult_writer.py`, `_gemm_ip_metadata` | copy a node's `gemm_ip_annotation` (a dict, set by a pass) into its manifest item; absent for other models | 3 |
| hls4ml-gemm `templates/catapult/build_lib.sh` | add `$GEMM_IP_CFLAGS` to the g++ flags; empty by default | 2 |
| atlas `run_atlas_flow.py` | for the target `nldpe`, load our passes before convert; `stop_after_package`, a stop after gemm-ip-gen | 12 |

hls4ml's `compile()` and `trace()` write the project again; the writer then emits the mode again, so the manifest
keeps it.

## 7 Validation

| what | check (the run prints it) | adversarial cases |
|---|---|---|
| the C++ model alone (`nldpe/test_csim.py`, a g++ harness) | the stream entry and `run()` against the oracle; I1 to I4 | $K \in \{1, R - 1, R, R + 1, 3R\}$, $N \in \{1, C, C + 1\}$, $M \in \{1 \ldots 4\}$; the largest sums; the fused byte 200 → −56; rows 9 calls apart stop the run |
| the generated code in C (`nldpe/csim_check.py`, `--csim`) | hls4ml builds the project with the package (g++) and runs 8 inputs: each GEMM's output and the model output equal the graph check's values; the library's symbols prove that each `<I>_ccore` is linked in | $M$ = 1, 4, 64; 128×64, 64×64, 100×40; a planted wrong mode is caught; a library without the package is detected |
| the core RTL in Icarus (`nldpe/rtl_check.py`, `--rtl`; `nldpe/test_rtl.py`), at 128×64 | per GEMM, the rows the model inputs give it: `c_row` equal to the graph check's values, `out_valid` `CORE_LAT` calls after `in_valid`, `out_last` on row $M - 1$, no error flag; the VTR core: its crossbar count by yosys, no runtime product by `lint_rtl.py` | $V \in \{1, 2, 3\}$, $H \in \{1, 2, 3\}$, both modes, $M$ = 1, 4, 64; the largest sums; `en` stalls of 1 to 200 clocks at 7 places; rows 17 calls apart; a reset at 5 places in a row (the fused mode holds after it); rows 9 calls apart raise the error flag; a wrong weight in a preload file is caught |
| Catapult (step 7): csim, synthesis, SCVerify with Questa | the generated C++ with `<I>_ccore` equal to the oracle; the complete RTL (Catapult's RTL around each core `gemm_<R>x<C>_<K>_<N>`, `gemm_top` and `dpe`) equal to the C run, frame by frame | the example MLP at 128×64, $M = 1$, the graph check's 8 inputs: 0 errors in 8 frames; the preload and the fused mode after reset hold under Questa |
| VTR (step 7, not run yet) | the crossbar count equal to the graph's | — |

## 8 Risks and gates

| risk | gate | response |
|---|---|---|
| the queue's flip-flops cost too much area at large $N$ | VTR's first build | a shorter queue with a proven bound on stalls, or rows fed `CORE_LAT` calls apart |
| the black box's area and delay for Catapult are `tensor_slice`'s rule, not ours | VTR's first build | values from our VTR builds |
| a black-box port of $8K$ bits is accepted at $K = 96$ (768 bits) only; $K = 2048$ gives 16,384 bits | the first Catapult run of a large GEMM | feed the $V$ lanes over $V$ calls |
