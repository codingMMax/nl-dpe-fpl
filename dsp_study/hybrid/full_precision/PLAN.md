# Full-precision Hybrid head: plan and status

Date: 2026-11-25. Status: steps 1 to 5 are done. The 4 builds are valid (section 10 of the main plan has the results).
The main plan is `dsp/full_precision/PLAN.md`: the goal, the rules, the precision, the kernel changes, the checks and
the decisions of the user. This file has only what is specific to the Hybrid head.

## 1. Files

The folder has the same five files as `hybrid/`.

| File | Source | Change |
|---|---|---|
| `proj.v` | `dpe/proj.v` | None: a byte-identical copy. The projections are crossbars, with the precision of the DPE. |
| `dimm.v` | `dsp/full_precision/dimm.v` | None: a byte-identical copy (the rule of D16). |
| `softmax.v` | `dsp/full_precision/softmax.v` | None: a byte-identical copy (the rule of D16). |
| `nl.v` | `hybrid/nl.v` | None: a byte-identical copy. It is the crossbar EXP/LOG unit, and no head uses it. |
| `attention.v` | `hybrid/attention.v` | `attn_core` and `o_rows` have the text of `dsp/full_precision/attention.v`. In `hybrid_attention`, the instance of the core gets `.QB(8), .OB(8)`: 8 bits for $Q$, $K$ and $O$. `xpose`, `pack`, `o_rows` and `hybrid_attention_o` are the text of `hybrid/attention.v`. |

`scripts/check_modules.py` checks each line of this table.

## 2. Precision of this head

| Value | Bits | Note |
|---|---|---|
| $Q$, $K$, $V$ | 8 | The low byte of the DPE, as today. |
| $S = QK^\top$ | 22, exact | `dsp_dimm` with `int_sop_4` and its raw output: no new logic. |
| $u$, $P$, $l$, `o_part`, $o$, $\alpha$ | 17, 17, 28, 29, 27, 18 | The same as the DSP-only head. |
| The reciprocal of $l$ | 22 | $l$ cut to 10 bits, with the shift of its row. |
| $O$ | 8 | The input of the DPE output projection: a round and a saturation in the final scale. |
| $Y$ | 8 | The low byte of the DPE, as today. |

## 3. Mapping that does not change

- The crossbars: three projections and the output projection, with the tiles of `hybrid/`.
- $B_{kv}$ = 16 keys in a block, and 32 at $C$ = 256 (D19). $S$, $Q$, the FIFO depths and the slots of the K and V
  memories are those of `hybrid/`.
- The token input and the $Y$ output are plane words, as in the DPE-based head. The testbench of today's head
  (`tb/tb_attention_o.v`) works as it is.

## 4. Driver

`hybrid/full_precision/run.py` is the driver of this head (rule 6 of the main plan). The commands, from `dsp_study/`:

| Command | Work |
|---|---|
| `python3 hybrid/full_precision/run.py ref <core\|head>` | It prints the inputs and the expected outputs of the smallest case, for a manual check. |
| `python3 hybrid/full_precision/run.py sim core [--jobs 8]` | iverilog on `attn_core` of this folder with 8-bit $Q$ and $K$ and an 8-bit $O$. |
| `python3 hybrid/full_precision/run.py sim head [--small] [--dpe 512x256]` | The head with the output projection at $d_{model}$ = 128, $n$ = 128, on the crossbar twins of `rtl/sim`. The default crossbar is $128 \times 64$. `--small`: 32 tokens. |
| `python3 hybrid/full_precision/run.py vtr <128\|768> <128x64\|512x256> [--dry]` | One build at $n$ = 2048 with the seeds 11, 13 and 17. Only on the user's go. |
| `python3 hybrid/full_precision/run.py table` | The six builds of the plan against the points of the page. |

- The driver uses `ref.py`, the testbenches and the functions of `dsp/full_precision/run.py`. This folder has no
  second copy of them.
- The checks of `dimm.v` and `softmax.v` run in `dsp/full_precision/`. The gate shows that the copies here are
  identical.
- Run files: `work/full_precision/hybrid/` for the simulations, `work/full_precision/vtr_run/hybrid/` for the builds.

## 5. Steps

| # | Work | Check | Status |
|---|---|---|---|
| 1 | The kernels and `attn_core` (steps 3 to 6 of the main plan). | | Done 2026-11-24 |
| 2 | The four copies of section 1, `attention.v` and the driver. | `scripts/check_modules.py`: no difference. `run.py sim core`: 11 cases, 2,560 words, 0 wrong, no FIFO error; $O$ against a float64 attention: 0.62 LSB of $V$ or less (the rounding of an 8-bit $O$ is 0.5). | Done 2026-11-24 |
| 3 | `run.py sim head`: the head simulation at $d_{model}$ = 128, $n$ = 128, at $128 \times 64$ (rule 5 of the main plan). | 1,024 plane words of $Y$, 0 wrong, against `ref.py`. 4,266 cycles from start to done; today's head has 4,240 (the divider of the reciprocal adds 13 cycles in each of the 2 softmax runs). | Done 2026-11-24 |
| 4 | `run.py sim head --dpe 512x256`: the same simulation with 32 keys in a block (the user's go). | 1,024 plane words of $Y$, 0 wrong. 3,550 cycles; today's head has 3,537. | Done 2026-11-25 |
| 5 | `run.py vtr`: 4 builds, $d_{model}$ = 128 and 768, at $128 \times 64$ and $512 \times 256$, 3 seeds each. | The crossbar count and the DSP count of each build. | Done 2026-11-25: 3 seeds valid for each build. $128 \times 64$: 6,890 and 7,161 tiles (today 4,956 and 5,257), 68.2 and 70.6 MHz (today 104.8 and 104.6), 5 and 30 crossbars, 426 DSPs; the first run stopped in the sizing step, and the second run (the user's go: 8 sizing tries) is valid. $512 \times 256$: 18,020 and 18,256 tiles (today 12,152 and 12,377), 50.8 and 49.4 MHz (today 84.5 and 83.1), 4 and 9 crossbars, 1,634 DSPs. Folders: `work/full_precision/vtr_run/hybrid/<d_model>/<RxC>/`. |

## 6. Hardware

The DSP counts follow from the RTL (`dsp_count` of the driver; the VTR gate of each build checks them). Each seed of the
4 builds has its count: 426 at $128 \times 64$ and 1,634 at $512 \times 256$.

| Unit | $128 \times 64$: DSPs today → new | $512 \times 256$: DSPs today → new |
|---|---|---|
| $QK^\top$ DIMM | 128, no change | 512, no change |
| $PV$ DIMM | 128 → 256 | 512 → 1,024 |
| Softmax | 33 → 42 | 65 → 98 |
| Head | 289 → 426 | 1,089 → 1,634 |

- The DSP counts of today are measured (`results/attention_o_n2048.csv`): 289 and 1,089.
- The head has 4,956 to 5,257 tiles today at $128 \times 64$ and 12,152 to 12,377 at $512 \times 256$. The new DSPs add
  548 and 2,180 tiles. The CLBs and the memories grow too.
- The crossbar count does not change: 5 and 30 at $128 \times 64$, 4 and 9 at $512 \times 256$.
- Cycles at $n$ = 2048: 557,380 → 557,393 at $128 \times 64$ and 148,129 → 148,233 at $512 \times 256$ (the counter
  model of today's head with 13 more cycles in each softmax run; it gives each simulation of this head exactly).
