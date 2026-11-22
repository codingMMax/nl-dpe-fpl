# DSP study: experiment plan

Revision 42, 2026-11-20. This file holds the plan (sections 1 to 9) and the results of the sweep (section 10).

## 1. Question

The study compares three attention heads with the output projection on one FPGA: DSP-only, Hybrid and DPE-based.
The DSP-only head is the baseline. The DPE-based head and the Hybrid head get the same evaluation (D28).

- At each crossbar, $d_{model}$ and $n$, find the gain of the DPE-based head and of the Hybrid head over the DSP-only
  head (section 4).
- Find how $d_{model}$, $n$, $R$ and $C$ move the gain, and which part of the gain (area or time) moves it.

## 2. The three heads

Each head has the Q, K and V projections, the $QK^\top$ DIMM, the softmax, the $PV$ DIMM, and the output projection of
one head, $[n, d_{head}, d_{model}]$ (D1).

| Head | Projections | DIMMs | Softmax | FPGA |
|---|---|---|---|---|
| DSP-only (`dsp/`) | DSP GEMV, weights in BRAM | DSP | table | `arch/original_auto.xml`, no DPE column |
| DPE-based (`dpe/`) | crossbars (`gemm_top`) | crossbars | ACAM | `arch/nl_dpe_<R>x<C>_auto_both.xml` |
| Hybrid (`hybrid/`) | crossbars (`dpe/proj.v`) | DSP (`dsp/dimm.v`) | table (`dsp/softmax.v`) | as the DPE-based head |

- The K and V memories are in the head, with no pins (D11). The weights are in place before the run (D12).
- The Hybrid head uses the kernel files of `dpe/` and `dsp/` byte for byte. Only `hybrid/attention.v` holds glue (D16).
- Tiling at one crossbar (`scripts/mapping.py`): $B_{kv} = 16$ keys in a block, $S = \min(n, C)$ query rows in a tile,
  $Q = C/8$ values in a word. At $C = 256$ the Hybrid head takes $B_{kv} = 32$, a multiple of $Q$ (D19). Its top then
  gives the core an o_part FIFO of two blocks (512 words). The DSP-only head keeps the
  $128 \times 64$ tiling ($S = 64$, $Q = 8$) at each point (D3).
- The DSP-only output projection has $2\,d_{model}$ DSPs (D2), in $d_{model} / N_I$ instances of $N_I$ columns, $N_I$
  the largest power of two that divides $d_{model}$ (D25: 9 instances of 64 at $d_{model} = 576$). The attention core of the Hybrid and DSP-only heads has
  FIFOs that grow with $n$ (D8).

## 3. Sweep

**Crossbars (6).** The $R$ sweep at $C = 64$: $64 \times 64$, $128 \times 64$, $256 \times 64$, $512 \times 64$. The $C$
sweep at $R = 512$: $512 \times 64$, $512 \times 128$, $512 \times 256$.

**$d_{model}$ (6), with $d_{head} = 64$.** 128 (BERT-Tiny), 192 (DeiT-T), 256 (BERT-Mini), 384 (DeiT-S), 576
(MobileLLM-125M, SmolLM-135M), 768 (BERT-base).

**Sequence length (5).** $n \in \{128, 256, 512, 1024, 2048\}$. Each point has one build, at $n = 2048$ (D22).

**Points.** A point is one head at one crossbar and one $d_{model}$. Each of the three heads has a point at each
$d_{model}$ (D23). The DSP-only head has no crossbar, so it has one point for each $d_{model}$ (D3).

| Head | Points | Runs (3 seeds) |
|---|---|---|
| DSP-only | 6 | 18 |
| Hybrid | 36 | 108 |
| DPE-based | 36 | 108 |
| Total | 78 | 234 |

The 234 runs are 78 syntheses and 234 VPR runs. Two VPR runs of each point use the netlist of its synthesis (D20).
`python3 dsp_study/status.py` prints these counts and the state of each point.

## 4. Method

- **Build at $n = 2048$ (D22).** The RTL takes $n$ as a build parameter (`NSEQ`): it sets the memories, the FIFOs and
  the counters. The tiles and the Fmax of the build at $n = 2048$ hold at each $n$ of the sweep. The cycles at a
  shorter $n$ assume a length register that sets the loop counts at run time. The RTL has no such register, so these
  cycles are estimates.
- **Cycles.** DPE-based: the legacy simulator (`run.py sweep sim`). Hybrid and DSP-only: `scripts/dsp_cycles.py`, a
  model from the counters of the RTL with no fitted term:
  $\text{cycles} = t_Q + N_{TQ} + C_H + 6 + \mathrm{LEAD} + R_B \left( (B + 3)\,T + S + c \right)$, with $B = n/16$ key
  blocks, $R_B = n/S$ runs, $T = S\,B_{kv}/Q$ cycles for each block, $c$ = 48 (Hybrid) or 12 (DSP-only), and $t_Q$
  the cycle when the first $S$ rows of Q are in the core. The model agrees with 12 simulated heads and 25 simulated
  core cases at $128 \times 64$.
- **VTR.** Channel width 300. Seeds 11, 13 and 17, one flow run for each seed, no retry. The Fmax of a point is the
  mean of its seeds, all from one source text (D17).
- **Driver (`scripts/build.py`, D20).** A build is one point: `<d_model>_<RxC>` for the Hybrid and DPE-based heads,
  `<d_model>` for the DSP-only head. Each build is one process (`build.py launch --jobs N`, the largest first). A build
  does its seeds in order, 11, 13, 17, with no command between them. Before its VPR run, each seed looks for the
  synthesis cache of its build. With no cache of the build's key, the seed first runs the synthesis (elaboration,
  Parmys, ABC) and writes the cache. Then the sizing of the build, one time: its device follows D15. Each seed then
  runs VPR only on the cache (`-starting_stage vpr`) with the target utilization of the sizing. The key is the
  checksum of the top (no comments, no blank lines) and of the arch file. A record has its key and the rule.
- **Device size (D15).** The busiest block type of each build (CLB, DSP, memory, crossbar or pad) is at most 90 %
  used, on each head. The sizing packs the netlist at VPR's auto size (`vpr --pack`: no placement, no routing
  graph). There the busiest type has the use $M$ and the device the utilization $U$ (VPR's measure: the area of the
  used blocks over the grid). The target utilization is $U \cdot 0.9 / M$, so the grid grows by $M / 0.9$. A packing at
  the target checks it; a type above 90 % lowers the target and packs again. A build with $M \le 0.9$ at auto size
  keeps the auto size. Each seed record has the device and its busiest type; the gate `headroom` checks 90 %.
- **Queue (`build.py queue --jobs N --min-free G`).** One process runs the sweep. Each pass (30 s) it finds the state
  of each build and writes the record `work/vtr_run/queue.txt`: finished, running, killed (a run of the build did not
  end), unlaunched (with or without a synthesis cache), failed (a record of a failure: it waits for the user). While
  fewer than N builds run, each counted, and G GiB or more is free, it starts the next build: the killed builds first,
  then the unlaunched builds, the largest first. A build that a signal ended waits 30 minutes before its new start
  (`--backoff`), so that it does not meet the same memory again. Today: `--jobs 30 --min-free 35`.
  `build.py queue --show` writes and prints the record and starts nothing. `build.py mem` gives the memory of each build that runs. A record has the peak memory of its unit.
- **Memory gate (D26).** Before each VPR seed, the build predicts the seed's peak: the largest peak of its seeds that
  ended ($\times 1.02$), else $k\,W H$ of its sized device, $k = 1.5 \times 10^{-4}$ GiB for the DSP-only and Hybrid
  heads and $2.0 \times 10^{-4}$ for the DPE-based head. The seed starts when the free memory, less the memory that the
  other builds still take, is at least its peak $+ 10$ GiB. A running build with its device takes its peak less the
  memory of its VPR now (its full peak between two seeds). A build at the gate (the file `waiting`) takes its full peak
  only for the builds that came after it: first come, first served. The check goes under one lock (`gate.lock`).
- **Resume.** Start the same command again. A unit (the synthesis, a seed) with a record is not built again. A unit
  folder with no record is a run that did not end: the driver renames it to `<name>.killed-<time>` and runs the unit
  again. A seed record of an older text or of another sizing rule is not a result of the build: the driver renames its
  folder to `<seed>.older-<time>` and runs the seed again. A flow that a signal ended gets no record and stops its build; nothing runs again by itself (a signal: a return
  code below 0 or above 128). A flow that
  failed for another reason has a record and stays failed. A build has a lock: a second process for it stops. A kill
  loses the unit in flight only: one synthesis or one VPR run for each build.
- **Folders.** Under `work/vtr_run/` (`status.py`: `build_dir`, `seed_dir`):

  ```
  <impl>/<d_model>/<RxC>/      hybrid or dpe; the DSP-only head: dsp/<d_model>/
    gen/                        the generated top
    elab/                       the Yosys elaboration (the top name, the crossbar count)
    synth/                      the synthesis run: vtr.json (its record), flow.log, the VTR files
    size/                       the sizing: size.json (the target and the device), the packings at auto size and at the target
    cache/                      <stem>.blif (the netlist after ABC) and key.json (its key, its synthesis gates)
    11/  13/  17/               one seed: vtr.json (the record), flow.log, the VPR files
    build.log, lock             the log of the build (launch: also run.out); the lock of its process
  ```
- **Gates of a build.** The flow passes. The crossbar count and the DSP count are equal to the mapping. No register
  folds to a constant.

$$\mathrm{tiles} = \mathrm{CLB} + A \cdot \mathrm{crossbars} + 4\,\mathrm{DSP} + 2\,\mathrm{mem}, \qquad
\mathrm{ADP} = \mathrm{tiles} \cdot \frac{\mathrm{cycles}}{F_{max}}$$

- $A$ is the cell count of one crossbar tile: 6 at $64 \times 64$ and $128 \times 64$, 10 at $256 \times 64$, 18 at
  $512 \times 64$ and $512 \times 128$, 36 at $512 \times 256$ (`sim/legacy/platform/area.py footprint`).
- Throughput per area: $10^6 / \mathrm{ADP}$ in inference/s/tile, with the ADP in tile·µs.
- Gain of a head (D28): the ADP of the DSP-only head over the ADP of the head, at the same $d_{model}$ and $n$. It is
  the throughput per area of the head over that of the DSP-only head. Above 1 the head is better.
- The two parts of the gain:
  $\mathrm{gain} = \dfrac{\mathrm{tiles}_{DSP}}{\mathrm{tiles}} \cdot \dfrac{\mu s_{DSP}}{\mu s}$, the area part times
  the time part. The area part is the same at each $n$ (D22).
- Seed range of a gain (R1): the gain from the seed values that favor the head most (its highest seed Fmax and the
  lowest seed Fmax of the DSP-only head) and least (the opposite).
- FLOPs of one head: weight-static projections (Q, K, V, output) $8\,n\,d_{model}\,d_{head}$; DIMMs ($QK^\top$, $PV$)
  $4\,n^2\,d_{head}$ (`head_sweep.flops`).
- DIMM share: the FLOPs of the DIMMs over the FLOPs of the head, $100\,n / (n + 2\,d_{model})$ percent
  (`head_sweep.dimm_share`). It depends on $n / d_{model}$ only.
- Compute density (D30): the FLOPs of one inference times the throughput per area, in MFLOP/s per tile
  (`head_sweep.density`). It compares points with a different number of FLOPs. Higher is better. It is a column of
  `results/attention_sweep.csv` and the measure of section 10; no chart shows it (D31).

## 5. Time and memory

These are estimates from earlier builds of the same heads at $n = 128$.

- The DPE-based head at $512 \times 256$ sets the end: 14 to 18 h for each point. Its 18 VPR runs need 18 GiB each,
  so they go in about 4 groups of 5 to 8 h.
- The DSP-only head at $d_{model} = 768$ takes 9 h and needs 62 GiB in VPR, so its 3 VPR runs go one at a time.
- A synthesis needs up to 3.6 GiB, so the 78 syntheses do not all fit at one time in 107 GiB. The long ones start
  first.
- The sweep ends in 2 to 3 days on 64 cores and 107 GiB. A build at $n = 2048$ has more memory blocks than a build at
  $n = 128$ and can take longer. The trial of step 2 gives its time and memory.

## 6. Steps before the launch

| Step | Work | Check | User's go |
|---|---|---|---|
| 0 | Clean the builds at $n = 128$: `python3 dsp_study/work/clean_fresh_start.py` (dry run), then `--go`. | The dry run lists 80 GiB to delete and 4 result files to archive. | the user runs it |
| 1 | D19: $B_{kv}$ for each head in `mapping.py`, and the o_part FIFO of two blocks for the Hybrid head (`hybrid/attention.v`: the top passes `OF_DEPTH`, 512 words at $C = 256$). Done 2026-11-18. | `status.py` shows no stopped point. `tb/test_mapping_shapes.py` has a test for each head at $C$ = 64, 128, 256. The first Hybrid build at $512 \times 256$ elaborates. | done |
| 2 | The largest builds first: start them (`build.py launch --impl ... --dm ... --xbar ...`) and read the memory (`build.py mem`). The driver, the cache and the resume passed the smoke test (`build.py smoke`, 2026-11-18). | Seeds 13 and 17 use the cache. The time, the memory, the tiles and the Fmax at $n = 2048$. | yes |
| 3 | DPE-based cycle records at the 36 (crossbar, $d_{model}$) pairs and the 5 values of $n$ (legacy simulator, minutes). | A record for each pair and $n$. | yes |
| 4 | Mapping check of the 78 points at $n = 2048$. | `status.py` shows no stopped point. | no |
| 5 | Memory plan (`scripts/mem_plan.py`). | The peak stays below 107 GiB. | no |
| 6 | Launch the other builds, in groups by the free memory, one flow run each, no retry. `run.py` makes the arch file of each new crossbar (`scripts/arch.py`). | `status.py`: 78 points done. | yes |

## 7. Risks

| # | Risk | Action |
|---|---|---|
| R1 | One seed gives an Fmax noise of 13 to 17 %. A gain near 1 can change its side. | Three seeds (D17). Give each gain with the range of its seeds. |
| R2 | The DPE-based head at $512 \times 256$ takes more than 18 h or more than 18 GiB for each seed. | Start it first. Step 2 measures a build at $n = 2048$. |
| R3 | The cycle models have simulations at $128 \times 64$ only. The attention core has simulations up to $n = 1024$. | Give the cycles at the other crossbars and at $n = 2048$ as model values. |
| R4 | The cycles at a shorter $n$ assume a length register that the RTL does not have (D22). | Give them as estimates. A length register in the RTL needs the user's approval. |
| R5 | The Fmax of the DSP-only head falls with $d_{model}$, and the cause is not known. The fall changes the time part of the gain. | Read the critical path of the DSP-only builds. |

## 8. Files

| What | Where |
|---|---|
| RTL of the heads | `dsp/`, `dpe/`, `hybrid/` (`attention.v` and the kernel files) |
| Mapping, tops | `scripts/mapping.py`, `scripts/gen.py`, `scripts/run.py`, `scripts/arch.py` |
| Driver of the builds | `scripts/build.py` (`list`, `run`, `launch`, `smoke`); the checks of a build: `scripts/vtr.py` |
| Cycle models | `scripts/dsp_cycles.py` (Hybrid, DSP-only); the legacy simulator through `run.py sweep sim` (DPE-based) |
| Result tables and page | `results/`: `scripts/collect.py` (the records of `work/vtr_run` → `attention_o_n2048.csv`, one row for each point), `scripts/head_sweep.py` (→ `attention_sweep.csv`, each point at each $n$: the gain, its seed range and its two parts), `scripts/page.py` (the page) |
| Build records | `work/vtr_run/<impl>/<d_model>/<RxC>/<seed>/vtr.json` (DSP-only: `work/vtr_run/dsp/<d_model>/<seed>/vtr.json`) |
| Cycle records (DPE-based) | `work/runs/dpe/<RxC>/attention_o_<shape>/result.json` |
| State of the sweep | `status.py` (`-v`, `--seeds`, `--selftest`) |
| Tests | `tb/test_*.py`; RTL checkers `tb/check_*.py` |

## 9. Rules

The rules of the plan. Code and RTL comments cite them by number.

| # | Rule |
|---|---|
| D1 | The output projection is the share of one head, $[n, d_{head}, d_{model}]$. |
| D2 | The DSP-only output projection has $2\,d_{model}$ DSPs: the time of one Q, K or V projection. |
| D3 | One DSP-only head for each $d_{model}$, with the $128 \times 64$ tiling. It is the reference at each crossbar. |
| D7 | Energy is not in this plan. |
| D8 | The attention core of the Hybrid and DSP-only heads has FIFOs that grow with $n$. |
| D9 | The DSP-only head computes the output projection after each softmax run. |
| D11 | No memory is outside the head: the K and V memories are in the head, with no pins. |
| D12 | No load logic for the weights: they are in place before the run. |
| D13 | `dpe/` writes the two softmax clamps as bit tests; Parmys folds them, and the gate on folded registers passes. |
| D15 | Device size: the busiest block type of each build at most 90 % used, the same rule on each head (the user, 2026-11-18; it replaces target utilization 0.11 on the DSP-only head, and VPR's auto size on the two other heads). The DSP-only head runs on `arch/original_auto.xml`. |
| D16 | The Hybrid head uses the kernel files of `dpe/` and `dsp/` byte for byte; glue only in `hybrid/attention.v`. |
| D17 | The Fmax of a point is the mean of seeds 11, 13 and 17, from one source text. Exceptions: D24 and D27. |
| D19 | $B_{kv}$ at $C = 256$: Hybrid 32, DPE-based 16. The Hybrid top passes the depth of the o_part FIFO (two blocks) to the core. |
| D20 | One synthesis for each point; the seeds run in order 11, 13, 17 and use its cache (VPR only). DSE stage 1 runs again with the DPE-based head after this sweep. |
| D21 | The crossbars and the $d_{model}$ values of section 3 (the user, 2026-11-17). |
| D22 | One VTR build at $n = 2048$ for each point; its tiles and Fmax hold at each $n$ (the user, 2026-11-17). |
| D23 | Each of the three heads has a build at each $d_{model}$; no estimate (the user, 2026-11-18). |
| D24 | Hybrid $768$, $512 \times 128$: seed 13 does not route (9 overused nodes); the Fmax of the point is the mean of seeds 11 and 17 (the user, 2026-11-18). The point is built again under D15: this holds if seed 13 fails again. |
| D25 | DSP-only top (`dsp/attention.v`): the output projection is $d_{model} / N_I$ instances of $N_I$ columns, $N_I$ the largest power of two that divides $d_{model}$ (the user, 2026-11-18; the same instances as before at 128 to 768, 9 instances at 576). |
| D26 | A memory gate before each VPR seed (section 4; the user, 2026-11-19). The launch check of the queue did not hold: the builds grow after their start, and the kernel killed DSP-only seeds 7 times on 2026-11-18 (VPR peak: about $1.3 \times 10^{-4}$ GiB for each grid cell, DSP-only 768 needs about 70 GiB). |
| D27 | DPE-based $576$, $512 \times 128$: seed 17 does not route (60 overused nodes). An extra seed 19 ran (`scripts/build.py run --seeds 19`, the user's go of 2026-11-19) and routes. The Fmax of the point is the mean of seeds 11, 13 and 19 (the user, 2026-11-20; it replaces the mean of 11 and 13 of 2026-11-19). `status.IN_MEAN` names seed 19; `collect.py` takes it only with a valid record of the same text, rule and VPR options. |
| D28 | The DSP-only head is the baseline; the DPE-based and the Hybrid heads get the same evaluation. The measure is the gain over the DSP-only head (higher is better), with its area part and time part. The turning point is not a result of the study (the user, 2026-11-20: "the turning-point is not useful"). |
| D29 | The page has no chart along the crossbar size: $R$ and $C$ move the gain little, and $d_{model}$ is the main factor (the user, 2026-11-20). Chart 2 answers when the DPE-based head is better (the break-even map over $d_{model}$ and $n$) and how much $d_{model}$ moves the gain (the gain against $d_{model}$, a band over $n$). |
| D30 | Chart 3 is the compute density against the DIMM share: one panel for each crossbar, one line for each head and $d_{model}$ through its five values of $n$ (the user, 2026-11-20: the chart of the FLOPs share and the throughput per area "looks separated and not aggregated"). It replaces that chart. The x axis is $\log(n / d_{model})$, so the 30 points of a head share one axis. |
| D31 | Chart 3 is again the FLOPs share and the throughput per area: one row for each crossbar, a panel for each $d_{model}$, the FLOPs share on the left axis and the throughput per area on the right axis (log), as in version 48 (the user, 2026-11-20: the chart of D30 has "too much overlapping", the view of all $d_{model}$ in one panel "looks like a bad idea", and the y axis must stay as before). The compute density stays a column of the table and the measure of section 10. |

## 10. Results (2026-11-20)

The last seed ended on 2026-11-20 at 02:14. Each of the 78 points has three seeds of one source text: 232 valid seeds
and the two failed seeds that D24 and D27 accept. The Fmax of a point is the mean of three seeds, with two
exceptions: Hybrid 768, $512 \times 128$ (seeds 11 and 17, D24) and DPE-based 576, $512 \times 128$ (seeds 11, 13 and
the extra seed 19, D27). The tiles and the Fmax come from these VTR builds at $n = 2048$. The cycles come from the
legacy simulator (DPE-based) and from `scripts/dsp_cycles.py` (Hybrid, DSP-only). The cycles at $n < 2048$ are
estimates (R4).

- Tables: `results/attention_o_n2048.csv` (78 points), `results/attention_sweep.csv` (390 rows, all ok: the gain,
  its seed range and its two parts).
- Page: `results/dpe_vs_dsp.html`, artifact `B7NRWjkF4TYCG8gq9gKWvw`, version 50. Chart 1 is the win map: the gain at
  each crossbar, $d_{model}$ and $n$. Chart 2 answers the two questions below: (a) the gain against $d_{model}$, a band
  over $n$; (b) the break-even map, the region of $d_{model}$ and $n$ where the DPE-based head is better. Chart 3 is
  the FLOPs share and the throughput per area (D31).

**How do the FLOPs mix, $n$ and $d_{model}$ move the compute density?** The share of the variance of
$\log_2$ compute density over the 30 points of a head that one factor explains: the DIMM share as a cubic in
$\log(n / d_{model})$, $d_{model}$ and $n$ as one mean for each value.

| Head | Crossbar | DIMM share | $d_{model}$ | $n$ |
|---|---|---|---|---|
| DSP-only | none | 12 % | 85 % | 9 % |
| DPE-based | $C = 64$ (4 crossbars) | 96 % | 39 to 41 % | 53 to 55 % |
| DPE-based | $512 \times 128$ | 64 % | 69 % | 23 % |
| DPE-based | $512 \times 256$ | 22 % | 77 % | 8 % |
| Hybrid | $C = 64$ (4 crossbars) | 91 to 93 % | 41 to 48 % | 45 to 50 % |
| Hybrid | $512 \times 128$ | 45 % | 75 % | 14 % |
| Hybrid | $512 \times 256$ | 11 % | 71 % | 18 % |

- $n$ sets the cycles and $d_{model}$ sets the area. At one $n$ the cycles of a head change by at most 0.4 % over
  $d_{model}$ (DSP-only: 5.3 %). From $d_{model}$ 128 to 768 the DSP-only head grows by 4.13× in tiles, and a head
  with crossbars by at most 1.095× (Hybrid $64 \times 64$). So a larger $d_{model}$ adds projection FLOPs at the same
  cycles: the heads with crossbars get them at almost no area, and the DSP-only head pays in tiles and Fmax.
- $C = 64$: the DIMM share sets the compute density of the DPE-based and the Hybrid heads. Their 30 points lie on one
  falling curve. DPE-based $128 \times 64$: 65.4 MFLOP/s per tile at a share of 7.7 % ($d_{model}$ 768, $n$ 128),
  8.5 at 88.9 % ($d_{model}$ 128, $n$ 2048). At $n = 2048$ the six values of $d_{model}$ give 8.5 to 13.8.
- DSP-only: $d_{model}$ sets the compute density, 14.1 to 17.9 MFLOP/s per tile at $d_{model}$ 128 and 3.7 to 8.3 at
  768. Along $n$ its line is about level at $d_{model}$ 128 and falls at 768 (8.2 to 3.7).
- $512 \times 128$ and $512 \times 256$: the lines of the six values of $d_{model}$ do not lie on one curve. The
  cycles of the DPE-based head grow by 54× from $n = 128$ to 2048 at $512 \times 256$, against 164× at
  $128 \times 64$. So at $d_{model}$ 128 its compute density rises with $n$ (3.7 to 6.6 at $n = 1024$). Its tiles are
  3.6 times those at $128 \times 64$, which keeps the density low.

**When is the DPE-based head better than the DSP-only head?** The gain rises with $d_{model}$ in each of the 30
series (crossbar, $n$) of each head. So each series has one break-even $d_{model}$: the $d_{model}$ where the gain
rises through 1 (`head_sweep.break_even`: linear interpolation of $\log$ gain between two sweep values). Above it the
DPE-based head is better. In brackets: the seeds for the head and against it (R1).

| Crossbar | $n = 128$ | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|
| $64 \times 64$ | 140 [131, 196] | 200 [175, 224] | 229 [208, 249] | 249 [227, 267] | 256 [235, 275] |
| $128 \times 64$ | below 128 [below, 131] | 179 [163, 187] | 215 [204, 226] | 236 [221, 252] | 244 [229, 261] |
| $256 \times 64$ | 132 [below, 137] | 185 [169, 197] | 222 [205, 235] | 246 [226, 260] | 256 [235, 268] |
| $512 \times 64$ | 145 [132, 161] | 202 [190, 212] | 235 [219, 249] | 256 [237, 271] | 265 [245, 280] |
| $512 \times 128$ | 248 [231, 267] | 241 [224, 260] | 248 [230, 267] | 260 [240, 278] | 266 [244, 283] |
| $512 \times 256$ | 352 [336, 366] | 362 [348, 376] | 310 [292, 325] | 296 [277, 311] | 294 [275, 309] |

- With $C = 64$ the break-even $d_{model}$ rises from about 130 to 145 at $n = 128$ to 245 to 265 at $n = 2048$, and it
  changes little above $n = 1024$. A longer sequence moves the FLOPs to the DIMMs, and the crossbars do not
  accelerate the DIMMs (the time part falls with $n$, reading 2).
- In model terms (the DPE-based head against the DSP-only head):
  - DeiT-S (384), SmolLM (576), BERT-base (768): the DPE-based head is better at each $n$ and crossbar.
  - BERT-Mini (256): better up to $n$ = 1024 or 2048 on the $C = 64$ crossbars (at the end the gain is about 1.0),
    up to $n = 512$ on $512 \times 128$, and at no $n$ on $512 \times 256$.
  - DeiT-T (192): better at $n = 128$ on the $C = 64$ crossbars, and at $n = 256$ on $128 \times 64$ and
    $256 \times 64$ only.
  - BERT-Tiny (128): the DSP-only head is better, except $128 \times 64$ at $n = 128$ (gain 1.03, inside the seed
    range).
- The Hybrid head has no break-even: it is better than the DSP-only head at each point.

**How much does each factor move the gain?** The share of the variance of $\log_2$ gain over the 180 points of a
head, and the range of the mean gain over the values of the factor:

| Factor | DPE-based | Hybrid |
|---|---|---|
| $d_{model}$ | 81 % (×7.3) | 90 % (×6.9) |
| crossbar | 11 % (×2.3, mainly $512 \times 256$) | 4 % (×1.6) |
| $n$ | 4 % (×1.6) | 1 % (×1.3) |

**Text for the paper ($d_{model}$, 93 words).** The model width $d_{model}$ decides the result. It explains 81 % of
the variance of the log gain of the DPE-based head, against 11 % for the crossbar size and 4 % for $n$. The crossbars
store the projection weights in place, so the DPE-based head grows by at most 2.4 % in tiles from $d_{model}$ 128 to
768. Over the same range the DSP-only head grows by 4.1× in tiles, and its Fmax falls from 113 to 65 MHz. The gain of
the DPE-based head thus rises about 7×, and the Hybrid head follows the same trend (90 % of its variance).

**Gain over the DSP-only head** (section 4; higher is better).

| Head | Lowest gain | Highest gain | Points with a gain of 1 or more |
|---|---|---|---|
| DPE-based | 0.25 ($512 \times 256$, $d_{model}$ 128, $n$ 256) | 7.94 ($128 \times 64$, $d_{model}$ 768, $n$ 128) | 117 of 180 |
| Hybrid | 1.70 ($512 \times 256$, $d_{model}$ 128, $n$ 256) | 33.1 ($256 \times 64$, $d_{model}$ 768, $n$ 128) | 180 of 180 |

The DPE-based head has a gain of 1 or more at 1 of 30 points at $d_{model}$ 128, 6 of 30 at 192, 20 of 30 at 256,
and at each point from 384 to 768. The gain of the Hybrid head is 3.9 to 10.0 times the gain of the DPE-based head
at the same point.

**Readings.**

1. **$d_{model}$: the gain of both heads rises with $d_{model}$, at each crossbar and $n$.** At $128 \times 64$ and
   $n = 2048$, from $d_{model}$ 128 to 768: DPE-based 0.50 to 3.70, Hybrid 2.67 to 18.0.
   - The area part gives most of the rise. The DSP-only head grows from 13,558 to 55,955 tiles (1,313 to 6,433
     DSPs). The DPE-based head grows by at most 2.4 % and the Hybrid head by at most 9.5 %. At $128 \times 64$ the
     area part goes from 0.66 to 2.68 (DPE-based) and from 2.74 to 10.6 (Hybrid).
   - The time part also rises, because the DSP-only Fmax falls from 113.3 to 65.3 MHz. The time part is highest at
     $d_{model} = 384$, where the DSP-only Fmax has its low point, 50.5 MHz (reading 6).
2. **$n$: the crossbar width sets the trend.** At $d_{model} = 768$, from $n = 128$ to 2048:

   | Crossbar | DPE-based | Hybrid |
   |---|---|---|
   | $128 \times 64$ | 7.94 to 3.70 (falls) | 31.1 to 18.0 (falls) |
   | $512 \times 128$ | 3.97 to 3.46 (about level: 3.46 to 4.20) | 23.9 to 26.8 (about level: 23.9 to 28.2) |
   | $512 \times 256$ | 1.85, 1.70 at $n = 256$, then up to 2.59 | 12.6, 11.9 at $n = 256$, then up to 22.9 |

   The area part does not change with $n$, so the time part makes this trend. At $C = 64$ the cycles of the
   DPE-based head grow faster with $n$ than the cycles of the DSP-only head (0.58 to 1.26 times them). At
   $512 \times 256$ they grow slower (0.47 to 0.34 times).
3. **$R$ (with $C = 64$): the gain changes little.** At one $d_{model}$ and $n$, the gain of a head changes by at most
   19 % over the four values of $R$. The four crossbars give the same cycles, and the tiles change by at most 14 %.
   The seed range of a gain is 22 % wide (median), so the sweep does not rank the four crossbars.
4. **$C$ (with $R = 512$): a wider crossbar trades area for time, and the trade pays only at a long $n$.**
   - The area part falls with $C$. At $d_{model} = 768$: DPE-based 2.37, 1.46, 0.75; Hybrid 10.5, 7.8, 4.5.
   - At $n = 2048$ the time part rises with $C$ (DPE-based 1.35, 2.37, 3.45; Hybrid 1.82, 3.42, 5.06). At $n = 128$ it
     does not rise (DPE-based 2.91, 2.72, 2.46).
   - So at $n = 128$ the gain falls with $C$: DPE-based 6.90, 3.97, 1.85; Hybrid 33.1, 23.9, 12.6 ($d_{model}$ 768).
     At $n = 2048$ it is highest at $512 \times 128$: DPE-based 3.21, 3.46, 2.59; Hybrid 19.2, 26.8, 22.9.
5. **The best crossbar of each head** (the highest gain at one $d_{model}$ and $n$). DPE-based: $128 \times 64$ at
   each $d_{model}$ and $n$. Hybrid: $512 \times 128$ at each $d_{model}$ for $n \ge 512$; a $C = 64$ crossbar
   ($256 \times 64$ or $512 \times 64$) at most points for $n \le 256$. The other $C = 64$ crossbars are within the
   seed range of $128 \times 64$ (reading 3).
6. **The DSP-only Fmax shapes the time part (R5).** The DSP-only Fmax is 113.3, 114.5, 88.7, 50.5, 62.5 and
   65.3 MHz at $d_{model}$ 128 to 768. It falls by 22 % from 192 to 256 and by 43 % from 256 to 384. This gives the
   peak of the time part at 384 and moves the gain at 256 and 384 up. The cause of the fall is not known. The action
   of R5 (read the critical path) is open.
7. **Seed spread (R1).** The spread $(\max - \min)/\mathrm{mean}$ of the seed Fmax has the median 9.4 % (DSP-only),
   8.8 % (Hybrid) and 7.6 % (DPE-based). The largest: 40.9 % (DSP-only 768: 50.3 to 77.0 MHz), 39.2 % (DPE-based
   576, $512 \times 256$) and 31.4 % (DPE-based 192, $64 \times 64$). At 20 of the 180 DPE-based points the seed range
   of the gain holds 1 ($d_{model}$ 128, 192, 256 and 576): there the seeds do not decide which head is better.
8. **The extra seed of D27.** Seed 19 of DPE-based 576, $512 \times 128$ routes at 103.4 MHz. With seed 19 in the
   mean, the point has 97.8 MHz (95.0 MHz with seeds 11 and 13 only), and its gain rises by 3 % (2.67 to 2.75 at
   $n = 2048$).
9. **Time and memory (measured).** The highest VPR peak is 59.7 GiB (DSP-only 768; section 5: 62 GiB). The
   DPE-based head at $512 \times 256$ takes up to 19.1 GiB (section 5: 18 GiB) and up to 4.2 h for one VPR seed.
   One seed took 7.9 h: DPE-based 768, $512 \times 256$, seed 13.
