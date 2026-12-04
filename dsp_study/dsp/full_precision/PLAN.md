# Full-precision DSP heads: plan and status

Date: 2026-11-25. Status: steps 1 to 10 are done. The 6 builds are valid (section 10).

## 1. Goal

Find if the results of the page change much when the DSP-only head and the Hybrid head compute with full precision.
The DPE-based head is the baseline. It does not change.

- Heads: the smallest ($d_{model}$ = 128) and the largest ($d_{model}$ = 768), each built at $n$ = 2048 (D22).
- DSP-only: it has no crossbar and keeps the $128 \times 64$ tiling (D3). 2 builds.
- Hybrid: $128 \times 64$ and $512 \times 256$. 4 builds.
- Result: a table of the tiles, the Fmax, the cycles and the ADP of these 6 points against the same points of the page
  (`run.py table`).

## 2. Rules (the user, 2026-11-24)

1. The folder has the same five files as `dsp/`: `attention.v`, `dimm.v`, `nl.v`, `proj.v`, `softmax.v`.
2. Each module keeps its ports and its instances. The mapping does not change: lanes, chains, slots, FIFO depths, K and
   V memories. The pins of the top module are identical.
3. Each file is a copy of the file of `dsp/`. Only the precision constants and the logic that the precision needs
   change.
4. Each edited file gets an iverilog simulation at the smallest size, against a Python reference that prints the
   expected values.
5. Then the head with the output projection is simulated at $d_{model}$ = 128, $n$ = 128.
6. The driver script of a head is in the `full_precision/` folder of that head. It launches the simulations and the
   VTR builds of that head.

The files of `dsp/`, `hybrid/` and `dpe/` do not change. Their builds and their simulations stay valid.

## 3. Precision

Source: `precision_bounds.py` (exp.md D39): the widths, and the integer model of the softmax. The widths are in bits.

| Value | Today | DSP-only | Hybrid | DSP mode of its multiply |
|---|---|---|---|---|
| $X$, $W$, $W_o$ | 8 | 8 | 8 | |
| $Q$, $K$ | 8 | 13 | 8 (DPE) | projection: 9×9 (`int_sop_4`) |
| $V$ | 8 | 8 | 8 (DPE) | projection: 9×9 |
| $S = QK^\top$ | 8 | 32, exact | 22, exact | DSP-only 18×19 (`int_sop_2`), Hybrid 9×9 |
| $u = d\,c$, the exp input | 8 | 17 (5 integer, 12 fraction) | the same | 27×27 (`mult_add_int_27x27`) |
| $P$ | 8 | 17 | 17 | |
| $l = \sum P$ | 8 | 28, exact | 28, exact | 27×27 for the low 26 bits; the high bits in CLBs |
| $PV$ of one block (`o_part`) | 21 | 29 | 29 | 18×19 |
| $o$, the sum of the blocks | 8 | 27 | 27 | 27×27, for $\alpha$ and for the reciprocal |
| $\alpha$ | 8 | 18 | 18 | |
| The reciprocal of $l$, with the shift of its row | 8 | 26 ($l$ cut to 14 bits) | 22 ($l$ cut to 10 bits) | |
| $O$ | 8 | 16 | 8 (the DPE input) | |
| $Y$ at the pins of the top | 8 | 8 | 8 (DPE) | DSP-only 18×19 |

- $Q$ and $K$ of the DSP-only head are the values of today with 5 more bits below them: the shift is
  $\log_2 d_{model} - 5$ and the saturation is at 13 bits. The saturation limit is that of today.
- $O$ of the DSP-only head is the value of today with 8 more bits below it. $Y$ is the exact sum of 30 bits, shifted by
  $\log_2 d + 8$ and saturated to 8 bits.
- The rows of $l$ and of the reciprocal are for $n$ = 2048. At $n$ = 128, $l$ has 24 bits and the reciprocal of the
  DSP-only head keeps 17 bits of $l$.
- At $C$ = 256 a block has 32 keys (D19): the block sum is 30 bits.
- The exp scale ($c$ and its two shifts) is a set of parameters of `attn_core`. The default is the assumption of
  `precision_bounds.py` (a full score range of ±50 nat). The area does not depend on these values.

## 4. Files

| File | Modules | Change |
|---|---|---|
| `proj.v` | `dsp_gemm`, `dsp_proj` | Two new parameters: `AB`, the bits of an A value (8; 16 for the output projection), and `CB`, the bits of an output value (8; 13 for $Q$ and $K$). The output is a shift and a saturation to `CB` bits. `AB` above 8 takes `int_sop_2`, two for each bank. The banks, the weight ports and the control do not change. |
| `dimm.v` | `dsp_dimm` | Two new parameters: `AB` and `BB`, the bits of an A and of a B value. 8 and 8 is today's module (`int_sop_4`). A wider value takes `int_sop_2`, two for each bank of A, in chains of the same length. With more than 4 chains, the chain sum has one more register. The banks, the slots, the copy and the control do not change. |
| `softmax.v` | `nl_table`, `dsp_softmax` | `nl_table` is the table of the exp unit: 256 entries of $2^{-i/256}$, each with the step to the next entry (`ref.py` writes it). `dsp_softmax` keeps its stages, slots and phases. Stage A: the maximum of scores of 22 or 32 bits. Stage B: $d$ = maximum − score, $u = d\,c$ on one DSP for each score lane, then the table, one linear step and a shift (5 cycles for $P$; today 1). Carry: $\alpha$ from one more exp lane. Stage E: one 27×27 multiply in each lane (today one `int_sop_4`); each `o_part` is rounded in the add. Final phase: a divider in CLBs gives the reciprocal of $l$ in place of the LOG table (13 to 20 cycles more in each run); the lanes multiply, shift by a constant and saturate to $O$. New parameters: `SB` (score bits), `OB` ($O$ bits), `CSH`, `CC`, `CE` (the exp scale). |
| `nl.v` | `nl_table`, `nl_clb` | The same `nl_table`. `nl_clb` is the exp unit alone: $u$ of 17 bits in, $P$ of 17 bits out, 4 cycles. No head uses this file. |
| `attention.v` | `attn_core`, `dsp_attention`, `o_rows`, `dsp_attention_o` | `attn_core`: new parameters `QB` and `OB` (the bits of $Q$, $K$ and of $O$) and the exp scale; the words of the three FIFOs and of `o_d` follow section 3; `PVD` is 16 + CH (today 12 + CH). `dsp_attention`: the $Q$ and $K$ projections give 13 bits; its port `o_d` has 16 bits for each value. `dsp_attention_o`: $O$ rows of 16 bits go into the output projection. `o_rows`: no change. The tops keep their parameter lists and their pins: the generator and the testbench of today's head work as they are. `OW` and `FS` stay in the lists and are not used. |

## 5. Driver and checks

Each `full_precision/` folder has one driver, `run.py` (rule 6). The commands of this folder, from `dsp_study/`:

| Command | Work |
|---|---|
| `python3 dsp/full_precision/run.py ref <proj\|dimm\|softmax\|core\|head>` | It prints the inputs and the expected outputs of the smallest case of a module, for a manual check. It starts no simulation. |
| `python3 dsp/full_precision/run.py sim <modes\|proj\|dimm\|softmax\|nl\|core>` | iverilog on one module. It compares each output word with the reference and prints the words, the wrong words and the cycles. `modes`: the simulation models of the two new DSP modes. |
| `python3 dsp/full_precision/run.py sim head [--small]` | The head with the output projection at $d_{model}$ = 128, $n$ = 128 (rule 5). `--small`: 32 tokens. |
| `python3 dsp/full_precision/run.py vtr smoke [--dry]` | The VTR smoke of step 2. Only on the user's go. |
| `python3 dsp/full_precision/run.py vtr <128\|768> [--dry]` | One build at $n$ = 2048 with the seeds 11, 13 and 17. Only on the user's go. `--dry` prints the top, the expected counts and the folders, and starts no flow. |
| `python3 dsp/full_precision/run.py table` | The builds that have records against the points of the page: tiles, Fmax, cycles, ADP. |

The files of this folder beside the five `.v` files:

- `run.py`: the driver. It uses the functions of `scripts/` and does not copy them: the generator of the top, and the
  VTR flow with its synthesis cache, its seeds and its memory gate (`scripts/build.py`).
- `ref.py`: the expected values of each module in plain integer arithmetic, on the functions of
  `precision_bounds.py`. It also writes the text of `nl_table`.
- `tb/`: the testbenches (`tb_*.v`, copies of today's testbenches with the new widths) and the simulation models of
  the DSP modes (`int_sop_2.v`, `mult_add_int_27x27.v`, and a copy of `tb/int_sop_4.v`). They are in a subfolder, so
  the folder keeps its five `.v` files. The head simulation uses `tb/tb_attention_o.v` of today as it is.

Outside the two folders:

- Run files: `work/full_precision/` (`dsp/` and `hybrid/` for the simulations, `vtr_run/` for the builds). The runs
  of the page in `work/vtr_run/` do not change.
- `scripts/check_modules.py` has the two folders as a second group: the kernel copies of the Hybrid folder are
  identical, `attn_core` and `o_rows` are identical in the two `attention.v`, `nl_table` is the text of `ref.py`, each
  folder has the five files of its parent, and the modules that the stage does not change are the text of the parent.
- `scripts/vtr.py`: the DSP cell gate counts the three DSP models (one line).
- `tb/test_full_precision.py`: the tests of `ref.py` and of the two drivers, with the other tests of the study.

## 6. Steps

| # | Work | Check | Status |
|---|---|---|---|
| 1 | Docs: `exp.md` D40. `precision_bounds.py` and D39: $o$ of 27 bits, and a final scale that shifts the reciprocal. | The 17 tests of `precision_bounds.py` pass. | Done 2026-11-24 |
| 2 | The simulation models of `int_sop_2` and `mult_add_int_27x27`. The driver. A VTR smoke of one small module. | `run.py sim modes`: 64 words, 0 wrong. `run.py vtr smoke`: 2 `int_sop_2` and 1 `mult_add_int_27x27` map to 3 DSPs (seed 11, 218 MHz; `work/full_precision/dsp/vtr_smoke/vtr.json`). | Done 2026-11-24 |
| 3 | `proj.v` | `run.py sim proj`: 21 cases, 432 words, 0 wrong (the $Q$/$K$ form, the $V$ form, the output form). | Done 2026-11-24 |
| 4 | `dimm.v` | `run.py sim dimm`: 15 cases, 3,456 words, 0 wrong. The 37 cases of `tb/check_dimm.py --src` pass on the 8-bit form. | Done 2026-11-24 |
| 5 | `softmax.v` and `nl.v` | `run.py sim softmax`: 36 cases with the scores of both heads ($n$ to 2,048), 108,992 words of $P$ and $O$, 0 wrong; $O$ against a float64 softmax: 0.03 LSB of $V$ or less with $O$ of 16 bits, 0.65 or less with $O$ of 8 bits. `run.py sim nl`: each $u$ of 17 and of 18 bits, 0 wrong. | Done 2026-11-24 |
| 6 | `attention.v` | `run.py sim core`: 11 cases, 2,560 words, 0 wrong, no FIFO error, the events in order; $O$ against a float64 attention: 0.006 LSB of $V$ or less. The same 11 cases with the widths of the Hybrid head: 0 wrong. | Done 2026-11-24 |
| 7 | `hybrid/full_precision/` and its driver (its plan) | `scripts/check_modules.py`: no difference (42 modules of today, 17 in the two new folders). | Done 2026-11-24 |
| 8 | The head simulation at $d_{model}$ = 128, $n$ = 128 (rule 5). | `run.py sim head`: 1,024 words of $Y$, 0 wrong, against `ref.py`. 7,490 cycles from start to done; today's head has 7,467. The Hybrid head: its plan. | Done 2026-11-24 |
| 9 | The step `vtr` of the two drivers, and the cycles of the new heads. | `run.py vtr <point> --dry` for the 6 points. The 6 shapes at $n$ = 2048 elaborate in iverilog. The 13 tests of `tb/test_full_precision.py` and the tests of today pass. | Done 2026-11-24 |
| 10 | 6 builds, 3 seeds each. `run.py table` against the page. | The crossbar count and the DSP count of each build. | Started 2026-11-24 23:58 (the user's go: all 6 builds). At 2026-11-25 11:10: 5 builds valid (the 2 Hybrid builds at $128 \times 64$ after a second run with 8 sizing tries, the user's go). At 16:32: the DSP-only build at $d_{model}$ 768 is valid (16.6 h, VPR peak 74.8 GiB). The results: section 10. Done 2026-11-25 |

## 7. Decisions of the user (2026-11-24)

1. $o$ has 27 bits, not 32. A 27×27 multiply is then sufficient for the carry and for the final scale: one DSP in each
   lane, as today. The model gives the cost at $n$ = 2048, as the largest error of $O$ in LSB of $V$: 0.041 against
   0.029 for gaussian scores of 3 nat. At $n$ = 128 there is no difference.
2. The VTR smoke of the two new DSP modes ran before the RTL work (one flow run).
3. $O$ has 16 bits in the DSP-only head. The port `o_d` of `dsp_attention` (the head without the output projection)
   is wider. The built top `dsp_attention_o` keeps its pins.

## 8. Hardware and cycles

The DSP counts follow from the RTL (`run.py`, `dsp_count`; the VTR gate of each build checks them). "Today" is
measured (`results/attention_o_n2048.csv`). A DSP is 4 tiles. No build of the new RTL exists.

| Point | DSPs today | DSPs new | Tiles today | More tiles from the DSPs |
|---|---|---|---|---|
| DSP-only, $d_{model}$ 128 | 1,313 | 1,834 | 13,558 | 2,084 (15 %) |
| DSP-only, $d_{model}$ 768 | 6,433 | 8,234 | 55,955 | 7,204 (13 %) |
| Hybrid $128 \times 64$, $d_{model}$ 128 | 289 | 426 | 4,956 | 548 (11 %) |
| Hybrid $128 \times 64$, $d_{model}$ 768 | 289 | 426 | 5,257 | 548 (10 %) |
| Hybrid $512 \times 256$, $d_{model}$ 128 | 1,089 | 1,634 | 12,152 | 2,180 (18 %) |
| Hybrid $512 \times 256$, $d_{model}$ 768 | 1,089 | 1,634 | 12,377 | 2,180 (18 %) |

- The new DSPs at $128 \times 64$: the $PV$ DIMM 128 → 256; the softmax 33 → 42 (32 lanes, 8 score lanes, 1 for the
  carry, 1 for $l$); DSP-only: the $QK^\top$ DIMM 128 → 256 and the output projection $2\,d_{model}$ → $4\,d_{model}$.
- The CLBs and the memories grow too (wider FIFOs, block registers and memories; the exp lanes; the divider). The
  builds measure them.
- Cycles: each softmax run has 13 to 20 more cycles (the divider), the $QK^\top$ DIMM of the DSP-only head has 1
  more, and each pass of its output projection has 1 more. The counter model of today's head with these three terms
  gives each simulated head and core exactly (`run.py`, `new_cycles`; `tb/test_full_precision.py`). At $n$ = 2048:
  DSP-only 588,426 → 588,445; Hybrid 557,380 → 557,393 at $128 \times 64$ and 148,129 → 148,233 at $512 \times 256$.
  The change is below 0.1 %.
- Fmax risk: the maximum tree of 32-bit scores in the softmax, and the 27×27 multiply of a lane.

## 9. The builds (step 10)

One build is 1 synthesis run and 3 VPR runs (the seeds 11, 13 and 17): 24 flow runs for the 6 points. A build has no
retry. The times and the memory of today's builds are measured (`work/vtr_run/`); those of the new builds are
estimates (more DSPs and wider logic).

| Build | Today: time, VPR peak | New: estimate |
|---|---|---|
| DSP-only, $d_{model}$ 128 | 1.7 h, 12.6 GiB | 2.5 h, 18 GiB |
| DSP-only, $d_{model}$ 768 | 15.7 h (synthesis 9.7 h), 59.7 GiB | 20 to 24 h, 75 GiB |
| Hybrid $128 \times 64$, each $d_{model}$ | 0.5 h, 3.2 GiB | 0.8 h, 5 GiB |
| Hybrid $512 \times 256$, each $d_{model}$ | 1.5 h, 10.3 GiB | 2 h, 15 GiB |

The 6 builds can run in parallel on the 125 GiB of the machine: the VPR runs of the DSP-only $d_{model}$ 768 build
start after its synthesis, when the other builds are at an end.

## 10. Results of the builds (2026-11-25)

Source: the records `vtr.json` of the seeds 11, 13 and 17 under `work/full_precision/vtr_run/`, printed by
`run.py table`. The Fmax is the mean of the three seeds. The cycles are those of the cycle model.

| Point | Tiles: today → new | Fmax (MHz): today → new | ADP: new / today | Record |
|---|---|---|---|---|
| DSP-only, $d_{model}$ 128 | 13,558 → 18,158 | 113.3 → 67.8 | 2.24 | 3 seeds valid, 1,834 DSPs |
| DSP-only, $d_{model}$ 768 | 55,955 → 66,530 | 65.3 → 56.7 | 1.37 | 3 seeds valid, 8,234 DSPs |
| Hybrid $128 \times 64$, $d_{model}$ 128 | 4,956 → 6,890 | 104.8 → 68.2 | 2.14 | 3 seeds valid, 5 crossbars, 426 DSPs |
| Hybrid $128 \times 64$, $d_{model}$ 768 | 5,257 → 7,161 | 104.6 → 70.6 | 2.02 | 3 seeds valid, 30 crossbars, 426 DSPs |
| Hybrid $512 \times 256$, $d_{model}$ 128 | 12,152 → 18,020 | 84.5 → 50.8 | 2.47 | 3 seeds valid, 4 crossbars, 1,634 DSPs |
| Hybrid $512 \times 256$, $d_{model}$ 768 | 12,377 → 18,256 | 83.1 → 49.4 | 2.48 | 3 seeds valid, 9 crossbars, 1,634 DSPs |

Against the DPE-based head of the page (the ADP of the head divided by the ADP of the DPE-based head; below 1, the
head is better):

| Head | DPE-based head | Today | New |
|---|---|---|---|
| DSP-only, $d_{model}$ 128 | $128 \times 64$ | 0.50 | 1.11 |
| DSP-only, $d_{model}$ 128 | $512 \times 256$ | 0.38 | 0.84 |
| DSP-only, $d_{model}$ 768 | $128 \times 64$ | 3.70 | 5.06 |
| DSP-only, $d_{model}$ 768 | $512 \times 256$ | 2.59 | 3.55 |
| Hybrid $128 \times 64$, $d_{model}$ 128 | $128 \times 64$ | 0.186 | 0.398 |
| Hybrid $128 \times 64$, $d_{model}$ 768 | $128 \times 64$ | 0.205 | 0.415 |
| Hybrid $512 \times 256$, $d_{model}$ 128 | $512 \times 256$ | 0.114 | 0.282 |
| Hybrid $512 \times 256$, $d_{model}$ 768 | $512 \times 256$ | 0.114 | 0.281 |

**The area.** The tiles of the six builds:

| Point | CLBs: today → new | DSP tiles (4 for each DSP) | Memory tiles (2 for each memory) |
|---|---|---|---|
| DSP-only, $d_{model}$ 128 | 5,522 → 7,282 | 5,252 → 7,336 | 2,784 → 3,540 |
| DSP-only, $d_{model}$ 768 | 22,193 → 24,710 | 25,732 → 32,936 | 8,030 → 8,884 |
| Hybrid $128 \times 64$, $d_{model}$ 128 | 2,544 → 3,510 | 1,156 → 1,704 | 1,226 → 1,646 |
| Hybrid $128 \times 64$, $d_{model}$ 768 | 2,697 → 3,631 | 1,156 → 1,704 | 1,224 → 1,646 |
| Hybrid $512 \times 256$, $d_{model}$ 128 | 5,518 → 8,682 | 4,356 → 6,536 | 2,134 → 2,658 |
| Hybrid $512 \times 256$, $d_{model}$ 768 | 5,563 → 8,724 | 4,356 → 6,536 | 2,134 → 2,672 |

**The clock.** `report_timing.setup.rpt` of seed 11 gives the 100 slowest paths of each build.

- The slowest paths end at a register that is as wide as a score: 32 paths in the DSP-only head (scores of 32 bits)
  and 21 or 22 paths in the Hybrid head (scores of 22 bits). They have 18 LUT levels with 16 scores in a word and 24
  with 32 scores, and no hard block. This is the maximum of a word in stage A of `softmax.v`: a tree of compares over
  the scores of a word, then the compare with `rmax`, in one cycle. Today's tree compares 8-bit values.
- The other paths of the report have 0 to 9 LUT levels: the address pins of the memories and the operand pins of
  `int_sop_2`. Their delay is routing on a larger device.

| Point | Slowest path (the maximum tree) | The slowest of the other paths | Today's period |
|---|---|---|---|
| DSP-only, $d_{model}$ 128 | 14.7 ns | 11.5 ns | 8.8 ns |
| Hybrid $128 \times 64$, $d_{model}$ 128 | 14.5 ns | 12.3 ns | 9.5 ns |
| Hybrid $128 \times 64$, $d_{model}$ 768 | 14.6 ns | 11.6 ns | 9.6 ns |
| Hybrid $512 \times 256$, $d_{model}$ 128 | 19.7 ns | 17.3 ns | 11.8 ns |
| Hybrid $512 \times 256$, $d_{model}$ 768 | 19.4 ns | 16.0 ns | 12.0 ns |

A register in the maximum tree can remove the first column only. The second column is then the limit: an estimate of
87 MHz for the DSP-only head, 81 to 86 MHz for the Hybrid head at $128 \times 64$ and 58 to 63 MHz at $512 \times 256$,
from one seed and the 100 paths of the report. No build has this change.

The DSP-only head at $d_{model}$ 768 (a $767 \times 767$ device) has a different limit. Each of its 100 slowest paths
of seed 11 goes from a register to a memory pin with no LUT: 16.9 to 17.0 ns of routing. 86 of them start at 2
address registers and end at the slices of 2 wide memories. The maximum tree is not in the 100 paths, and a register
there does not change the Fmax of this point. The first paths of seeds 13 and 17 are of the same kind (18.4 and
17.5 ns).

**The sizing step of the Hybrid builds at $128 \times 64$.** The first run of the two builds (2026-11-24) stopped in the
sizing step with no seed: the rule of D15 tried 4 target sizes then, and the fourth try gave a $176 \times 176$ device
with 426 of 473 DSPs used, 90.06 %. On the user's go of 2026-11-25 the sizing tries 8 targets at the most
(`scripts/build.py`, D15 of `exp.md`, `t_sizing_tries_8_targets` in `tb/test_build_gate.py`). The second run started at
10:38 from the synthesis caches and ended at 11:10: the seventh try gave a $178 \times 178$ device with 426 of 484 DSPs
used, 88.0 %, and the 3 seeds of each build are valid (5 to 6 min each, VPR peak 4.3 GiB).
