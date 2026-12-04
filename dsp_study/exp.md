# DSP study: experiment plan

Revision 52, 2026-11-25. This file holds the plan (sections 1 to 9) and the results of the sweep (section 10).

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
  the target checks it; a type above 90 % lowers the target and packs again, 8 times at the most. A build with
  $M \le 0.9$ at auto size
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
- Projection effect and core effect (D34). Two pairs of built heads, each pair at the same $d_{model}$ and $n$. An
  effect is the ADP of the first head over the ADP of the second (the throughput per area of the second over that
  of the first). Above 1, the second head is better.
  - Projection effect: $\mathrm{ADP}_{DSP} / \mathrm{ADP}_{Hyb,\,R \times 64}$. Only the projections differ: DSP GEMV
    units with the weights in BRAM, or crossbars. The attention core is the same ($S = 64$, $Q = 8$; the kernel files
    byte for byte, D16).
  - Core effect: $\mathrm{ADP}_{Hyb,\,R \times 64} / \mathrm{ADP}_{DPE,\,R \times C}$. The attention core differs:
    DSP DIMMs and the table softmax with $S = 64$, $Q = 8$, or crossbar DIMMs and the ACAM softmax with $S = C$,
    $Q = C/8$. The projections are the same file (`dpe/proj.v`); at $C > 64$ their crossbars are $R \times C$, not
    $R \times 64$ (the same $R$).
  - Each effect is exactly area ratio × cycle ratio × clock ratio: $\mathrm{tiles}_1 / \mathrm{tiles}_2$,
    $\mathrm{cycles}_1 / \mathrm{cycles}_2$ and $F_{max,2} / F_{max,1}$. All three come from the builds and the
    cycle runs; nothing is fitted.
  - The gain of the DPE-based head is the projection effect × the core effect (`head_sweep.effects`), exactly.
  - Normalized ADP (D36, D37): the ADP over the ADP of the DSP-based head (DSP-based = 1); lower is better.
    Charts 4 and 5 name the heads DPE-based, Hybrid-based and DSP-based (DPE-based, Hybrid and DSP-only elsewhere).
    - Projections: $\mathrm{ADP}(\text{Hybrid-based } R \times 64) / \mathrm{ADP}(\text{DSP-based})$ = 1 ÷ the
      projection effect.
    - Attention core: $\mathrm{ADP}(\text{DPE-based } R \times C) / \mathrm{ADP}(\text{Hybrid-based } R \times 64)$
      = 1 ÷ the core effect.
    - DPE-based: $\mathrm{ADP}(\text{DPE-based } R \times C) / \mathrm{ADP}(\text{DSP-based})$ = projections ×
      attention core = 1 ÷ the gain.
    - Each = tiles ratio × cycle ratio ÷ Fmax ratio, with ADP = tiles × cycles ÷ Fmax. The comparison is the
      DPE-based head against the DSP-based head; the Hybrid-based $R \times 64$ head is the step that makes the
      split exact.
- Core cycles (D32, chart 5). The cycles from the start of the first $QK^\top$ job to the end of the head without
  the output projection ($QK^\top$, softmax, $PV$). Hybrid and DSP-only: `dsp_cycles.py`. DPE-based: the legacy
  simulator (the first job of the $QK^\top$ DIMM) and `head_cycles` of the record. `scripts/time_split.py` writes
  them to `results/time_split.csv` (with fill and drain, the cycles before and after them). Projection work that
  overlaps the core counts as core.
- Attention core alone (D33), at $n = 2048$. The core is the same at each $d_{model}$ ($d_{head} = 64$); only the
  projections grow with $d_{model}$ (`head_sweep.core`).
  - Core tiling: $S$ query rows in a tile, $Q$ values in a word (section 2). The DSP $QK^\top$ DIMM has $Q$
    dot-product lanes; each lane gives one score ($d_{head}$ MACs) in each clock cycle.
  - Core throughput: the DIMM operations $4\,n^2\,d_{head}$ (1 MAC = 2 operations) over the core time
    $\mathrm{core} / F_{max}$, in GOPS. $F_{max}$: the build at $d_{model} = 128$, the head with the smallest
    projections. The core cycles must be the same at each $d_{model}$, to 0.5 %.
  - Core area (an estimate): the part of the head area that does not grow with $d_{model}$. It is the least-squares
    line of the tiles over the $d_{model}$ builds of the head, at $d_{model} = 0$; it holds the core and the fixed
    logic of the head. No build has the core alone.
  - Core throughput density: the core throughput over the core area, in GOPS per 1k tiles. Higher is better.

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
| Result tables and page | `results/`: `scripts/collect.py` (the records of `work/vtr_run` → `attention_o_n2048.csv`, one row for each point), `scripts/head_sweep.py` (→ `attention_sweep.csv`, each point at each $n$: the gain, its seed range and its two parts), `scripts/time_split.py` (→ `time_split.csv`: fill, core and drain of each point at each $n$; chart 5 takes the core cycles), `scripts/page.py` (the page) |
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
| D15 | Device size: the busiest block type of each build at most 90 % used, the same rule on each head (the user, 2026-11-18; it replaces target utilization 0.11 on the DSP-only head, and VPR's auto size on the two other heads). The DSP-only head runs on `arch/original_auto.xml`. The sizing tries 8 targets at the most (the user, 2026-11-25; 4 before: the two full-precision Hybrid builds at $128 \times 64$ stopped at 426 of 473 DSPs used, 90.06 %, after the fourth try, because the DSP count of the grid grows in steps). The rule and the records of the builds before do not change. |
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
| D32 | Charts 4, 5 and 6 come after chart 3 (the user, 2026-11-22: "build the chart 4 5 6 just after" chart 3, with plain and short text and self-explained labels and axes). Chart 4: the three steps of the gain of the DPE-based head (section 4) against $n$, one row for each crossbar, a panel for each $d_{model}$. Chart 5: the core rate against the crossbar width $C$ for the DPE-based core, the Hybrid core (the same $S$ and $Q$) and the DSP-only core. Chart 6: the time split (fill, core, drain) of the three heads, one row for each crossbar, a panel for each $n$, one $d_{model}$ at a time (a selector). Chart 5 is along the crossbar width: the user asked for it, so D29 does not apply to it. |
| D33 | Chart 5 is the throughput density of the attention core against the crossbar width (section 4), with standard measures: GOPS and GOPS per 1,000 tiles (the user, 2026-11-22: the y axis must be "the throughput density, to consider both area and delay"; "attention scores per clock cycle" is not a standard architecture term). The core area is the estimate of section 4 from the 78 builds. Builds of the core alone (9 builds, 27 VPR runs) give the exact area; they were offered, and the user did not ask for them. Chart 4 names each step by the two heads that it compares and the one unit that differs, in a table of the four heads (the user, 2026-11-22: the words "move to crossbars" and "as wide as the crossbar" were not clear). |
| D34 | Chart 4 is the gain of the DPE-based head as the projection effect × the core effect (section 4), each split into area, cycles and clock, at $n$ = 128 and 2048, one row for each crossbar, $d_{model}$ on the x axis (the user, 2026-11-23: show that the DPE-based head "wins so much on projection, but loses so much on core" from the data we have, with no new build). It replaces the three steps of D32. Chart 6 (the time split) is deleted (the user, 2026-11-23: it is "not very insightful"; the fill, core and drain boundaries are "not that precise"). A split of the area or the time into units needs builds or runs of each unit alone; the user does not want them, so the page has no such split. Chart 5 keeps its estimate (D33); its y axis is "Throughput density (GOPS per 1k tiles)". |
| D35 | Chart 4 is two lines against $d_{model}$: the projection win and the core loss (section 4), on one log axis, with the region where the projection win is larger (the DPE-based head is better) shaded; one row for each crossbar, a panel for $n$ = 128 and 2048. The split into area, cycles and Fmax is in the tooltips and the table, not in the drawing (the user, 2026-11-23: the stacked bars of D34 are "very weird and not intuitive"). The word for the clock ratio is Fmax. |
| D36 | Chart 4 is the normalized ADP (DSP-based = 1, lower is better, log axis) against $d_{model}$: three lines, the projections on crossbars, the attention core on crossbars, and the DPE-based head (their product), with the region where the DPE-based head is below 1 shaded (the user, 2026-11-23: "we just say normalized ADP on the y-axis. and we are comparing the DPE-based vs DSP-based, not hybrid"). The legend and the tooltips name only the DPE-based and the DSP-based heads; the Definitions say that the split uses the Hybrid builds. It replaces the two lines of D35. |
| D37 | Charts 4 and 5 name the heads DPE-based, Hybrid-based and DSP-based (the user, 2026-11-23: "we should still use the name DPE-based, Hybrid-based or DSP-based to keep the naming consistent"; "rename on the last two charts"). Charts 1 to 3, their tables and the kernel charts keep DPE-based, Hybrid and DSP-only. Chart 4: the y axis is "Normalized ADP (DSP-based = 1, log)"; the legend gives each line a short name and its formula as one ADP over another (section 4), and one line defines ADP; the tooltip gives the formula with the crossbar of the row and the tiles, cycles and Fmax ratios (the user, 2026-11-23: the labels of D36 did not say how the y value is calculated or what the metric is). |
| D38 | `exp_compare.py` measures the EXP unit of the heads against numpy `exp` (the user, 2026-11-23: "the actual exp() implementation in hybrid-based and DSP-based does not offer the same precision"; "purely behavior", "exactly same as what we have today"). Rows: DPE-based exp() (the ACAM form, `rtl/oracle/nldpe_ref.py` `acam_transform`, mode EXP: trunc8(1 + y + floor(y²/2))) and DSP/LUT-based exp() (the 256-entry table `exp8` read from `dsp/softmax.v`; the Hybrid head has the same file). Accuracy = the mean of the squared differences to numpy `exp` over 100 random int8 values (one sample, seed 0, for both rows); an output is read as the unsigned byte that the softmax consumes. The script builds nothing and reads the RTL text only. |
| D39 | `precision_bounds.py` gives the exact worst-case bit width of each stage of the integer attention head, with a lane cap (default 32 bits) and the arch DSP mode of each multiply (four 9×9, two 18×19 or one 27×27 product per DSP), for the DSP-only and the Hybrid head (the user, 2026-11-23: "treat the DPE-based as the baseline" and redesign the DSP-only head and the Hybrid DIMM and softmax at full precision; "settle the full precision"). Projection output: $15 + \lceil \log_2 d_{model} \rceil$ bits, 23 to 25 over the sweep. The DSP-only head cuts $Q$ and $K$ to 13 bits (the widest with an exact $QK^T$ sum in 32 bits) and $V$ to 8 bits; the Hybrid head has the 8 bits of the DPE. The softmax is integer. The exp input is the distance $u$ below the exact running maximum in $\log_2$ units with 12 fraction bits; $u = d\,c$, with $d$ cut to 18 bits and $c$ a 16-bit mantissa. $P = 2^{-u}$ has 17 bits for each $n$: the 18-bit port of the 18×19 mode sets this limit, and the exact sum of $PV$ over a block of 16 keys (29 bits) fits the cap. $l = \sum P$ is exact (28 bits at $n$ = 2048). Each block sum of $PV$ is rounded by $\log_2 n - 2$ bits (9 at $n$ = 2048) before the accumulator $o$ of 27 bits: $o$ is then one operand of the 27×27 mode, and the carry and the final scale take one DSP for each $o$. The carry is a multiply of $l$ and $o$ by $\alpha$ (18 bits, 1.0 = $2^{17}$). The final scale is a multiply by the reciprocal of $l$ and a saturation of $O$. $l$ is cut to its top $lb$ bits ($lb$ = 10 in the Hybrid head and 14 in the DSP-only head at $n$ = 2048), and the reciprocal also holds the shift of its row, so each $o$ takes one multiply and one constant shift. $O$ has 8 bits in the Hybrid head (the DPE input) and 16 bits in the DSP-only head (the widest power of two with an exact output sum in the cap). The script holds an integer model of the softmax and $PV$ and compares it with a float64 softmax of the same scores (its part 6). **Revised 2026-11-24** after a review (the user's go). The first form took $P$ as the widest that keeps the $PV$ sum of all $n$ keys in the cap (13 bits at $n$ = 2048), and $K = F - 1$. The model shows the cost at $n$ = 2048 (part 6 of the script, the largest error of $O$ over 64 rows): 0.54 LSB of $V$ for gaussian scores of 3 nat and 14.2 LSB in the worst case of 13 bits, against 0.04 and 0.10 with 17 bits (the worst case of 17 bits: 0.99). $K$ = 12 is sufficient: $K$ = 14 gives the same error of $O$. A maximum in integer $\log_2$ units with a shift carry is rejected: it doubles the weight that rounds to 0 (10.4 against 0.13 LSB of $V$ on its worst input, the scratch run `work/tmp/review_d39/check_design.log`), and it saves no DSP, because the lane multipliers also do the final scale. The arch `int_sop_2` has ports of 18 and 19 bits and a result and a chain of 37 bits. **Revised again 2026-11-24** for the RTL of D40: $o$ has 27 bits, not 32 (the user's decision; 32 bits give 0.03 against 0.04 LSB of $V$ for gaussian scores of 3 nat at $n$ = 2048, and no difference at $n$ = 128), and the final scale shifts the reciprocal, not $o$ (a shift of $o$ is a barrel shifter in each lane). The script is the bit-exact reference of that RTL. The score scale is an assumption of the script (a full range of ±50 nat). |
| D40 | The DSP-only head and the Hybrid head get a second RTL with the precision of D39, in `dsp/full_precision/` and `hybrid/full_precision/` (the user, 2026-11-24: examine if the results of the page "are getting significantly different if we let the dsp/ and hybrid/ to be as accuracy as possible, using as reasonable precision as possible"). The DPE-based head is the baseline and does not change, and the files of `dsp/`, `hybrid/` and `dpe/` do not change. The user's rules: each folder has the same five `.v` files as its parent; each module keeps its ports, its instances and its mapping (lanes, chains, slots, FIFO depths, K and V memories, crossbars), and the pins of the top are identical; each file is a copy of today's file, with a change only in the precision constants and in the logic that they need; each edited file gets an iverilog run at the smallest size against a Python reference that prints the expected values; then the head with the output projection is simulated at $d_{model}$ = 128, $n$ = 128; the driver script that launches the simulations and the VTR builds is in the `full_precision/` folder of its head (`run.py`). The points are the smallest and the largest head ($d_{model}$ = 128 and 768, built at $n$ = 2048) for the DSP-only head and for the Hybrid head at $128 \times 64$ and $512 \times 256$: 6 builds. The user's decisions of the same day: $o$ of 27 bits; a VTR smoke of the two DSP modes that are new in the study (`int_sop_2` and `mult_add_int_27x27`) before the RTL work; $O$ of 16 bits in the DSP-only head, so the port `o_d` of the inner module `dsp_attention` is wider and the pins of `dsp_attention_o` stay. The RTL as it is (2026-11-24): $Q$ and $K$ of the DSP-only head are today's values with 5 more bits below them (shift $\log_2 d_{model} - 5$, saturation to 13 bits at today's limit), and $O$ is today's value with 8 more bits below it (output projection shift $\log_2 d + 8$). A value above 8 bits takes `int_sop_2`, two for each memory bank, so the banks and the weight ports stay. The softmax has one `mult_add_int_27x27` for each score lane ($u = d\,c$, with the rounding on the add port), one for the carry distance, one for each $o$ lane and one for $l$; the exp unit is a table of 256 entries with one linear step; the reciprocal of $l$ comes from a divider in CLBs. The exp scale is a set of parameters of `attn_core`; its default is a full score range of ±50 nat. The DSP counts (the gate of each build): DSP-only 1,313 → 1,834 and 6,433 → 8,234; Hybrid 289 → 426 at $128 \times 64$ and 1,089 → 1,634 at $512 \times 256$. The cycles at $n$ = 2048 change by less than 0.1 % (the divider of each softmax run; the counter model of `scripts/dsp_cycles.py` with three new terms gives each simulated head and core exactly). Each kernel, the core and the two heads at $d_{model}$ = 128, $n$ = 128 match the integer model of `precision_bounds.py` bit for bit. The VTR smoke of the two DSP modes passed (3 DSPs, seed 11). The checks, the plan and its progress: `dsp/full_precision/PLAN.md` and `hybrid/full_precision/PLAN.md`. The builds of 2026-11-25 (seeds 11, 13 and 17 at $n$ = 2048; `run.py table`): the DSP-only head at $d_{model}$ 128 has 18,158 tiles and 67.8 MHz (today 13,558 and 113.3), and its ADP is 2.24 times today's; the Hybrid head at $512 \times 256$ has 18,020 and 18,256 tiles and 50.8 and 49.4 MHz (today 12,152 and 12,377; 84.5 and 83.1), and its ADP is 2.47 and 2.48 times today's. Against the DPE-based head of the page, the ADP of the DSP-only head at $d_{model}$ 128 goes from 0.50 to 1.11 ($128 \times 64$) and that of the Hybrid head at $512 \times 256$ from 0.114 to 0.28. The slowest paths are the maximum of a word in the softmax (a tree of 32-bit or 22-bit compares in one cycle; 18 and 24 LUT levels); the next paths are routing to memory and DSP pins on the larger device. The Hybrid head at $128 \times 64$ has 6,890 and 7,161 tiles and 68.2 and 70.6 MHz (today 4,956 and 5,257; 104.8 and 104.6): its ADP is 2.14 and 2.02 times today's, and 0.40 and 0.42 of the DPE-based head (today 0.19 and 0.21). These two builds are from a second run: the first stopped in the sizing step (D15, 90.06 % of the DSPs used after 4 tries; 8 tries since 2026-11-25). The DSP-only head at $d_{model}$ 768 has 66,530 tiles and 56.7 MHz (today 55,955 and 65.3): its ADP is 1.37 times today's, and 5.06 and 3.55 times that of the DPE-based head at $128 \times 64$ and $512 \times 256$ (today 3.70 and 2.59). Its 100 slowest paths are routing from a register to a memory pin on the $767 \times 767$ device, with no LUT; the maximum tree of the softmax is not among them. Section 10 of `dsp/full_precision/PLAN.md` has the tables. |
| D41 | The accuracy of the head implementations against a float64 attention (the user, 2026-11-25: evaluate the actual accuracy against the standard numpy implementation, whatever the RTL and the precision). Script: `accuracy.py`. Five implementations, each a wrapper that gives an `Attention` object with its layers (the projections and the output projection as GEMMs, $QK^\top$ as a DIMM, the online softmax with the $PV$ DIMM in it) and `run()`: `dpe` (the DPE-based head, its values from `rtl/oracle`, not from the simulator: the user, 2026-11-25), `dsp_draft` and `hybrid_draft` (the RTL of `dsp/` and `hybrid/`), `dsp_full` and `hybrid_full` (the RTL of `full_precision/`). The Hybrid projections are crossbar GEMMs from `rtl/oracle` too. The ground truth: $Y^* = \mathrm{softmax}(QK^\top/\sqrt{d})\,V\,W_o$ in float64, with $Q = XW_q$, $K = XW_k$, $V = XW_v$. The data: $X \sim \mathcal{N}(0, 1)$, $W_q, W_k, W_v \sim \mathcal{N}(0, 1/d_{model})$, $W_o \sim \mathcal{N}(0, 1/d)$, one seed. Each wrapper quantizes the float $X$ and $W$ with its own per-tensor scales (the largest absolute value, rounding) and gives $Y$ back as a real value with the scales that its shifts give. $X$, $W_q$, $W_k$ and $W_v$ take the most bits (8 to 2, the same for each) with no overflow in the projections of $X$: a DSP projection saturates, and a crossbar GEMM keeps the low byte of $XW$. $W_o$ takes the most bits with no overflow in the output projection of the $O$ of the ground truth. The ACAM forms stay as they are (EXP $= 1 + y + \lfloor y^2/2 \rfloor$, LOG $= y - 1$, 8 bits); the softmax of `dpe`, `dsp_draft` and `hybrid_draft` reads 1 LSB of a score as 1 nat and gives $O$ in units of $V$ (the $o/l$ of the oracle's epilogue). The full heads set the exp scale of the softmax (`CSH`, `CC`, `CE` of `attn_core`) from the scales of $Q$ and $K$, so that their temperature is $1/\sqrt{d}$. The metrics of $Y$: the relative RMS error $\lVert Y - Y^* \rVert / \lVert Y^* \rVert$, the cosine similarity, and the largest absolute error in units of the standard deviation of $Y^*$. The breakdown (the user, 2026-11-25): the relative RMS error of the real value of each layer's output ($X$, $Q$, $K$, $V$, the scores $S$, $O$, $Y$), against the ground truth at that layer (total: the error up to the layer) and against the float64 form of the layer on the real value of its own input (alone: the error that the layer adds). The float64 form of $S$ is $QK^\top/\sqrt{d}$; of $O$, the softmax of $S$ times $V$. The points: $d$ = 64, $d_{model}$ = 128, $n$ = 128 and 2048, the crossbars $128 \times 64$ and $512 \times 256$ ($B_{kv}$ 16, and 32 for the DSP kernels at $C$ = 256: D19). `tb/test_accuracy.py` checks each wrapper bit for bit against the references of the RTL. The result (2026-11-25, seed 11, $d_{model}$ 128): `dsp-full` has a relative RMS error of 0.19 and 0.39 and a cosine of 0.98 and 0.93 at $n$ = 128 and 2048 (7-bit inputs; its core matches a float attention of its own $Q$, $K$, $V$ to $8 \cdot 10^{-4}$, so the inputs set the error); `hybrid-full` 1.2 and 1.5, cosine 0.63 and 0.62 (3-bit inputs: the crossbar keeps the low byte); `dpe`, `dsp-draft` and `hybrid-draft` have a cosine of $-0.07$ to $0.06$ (the ACAM placeholder forms). On this data $O$ is 10 % to 17 % of $V$ (the attention is near uniform), and that makes each error of the scores larger in $O$. **Replaced by D43 (2026-11-26)**: the placeholder forms and the low byte of the crossbar made these results of `dpe`, `dsp-draft` and `hybrid-draft` meaningless, and the rule of the input bits gave the crossbar heads 3 bits. |
| D42 | The ACAM EXP as decision trees (the user, 2026-11-25: the trees of one layer of BERT-Large on SQuAD, `bert.encoder.layer.0.attention.self.matmul1.acam_exp.zip`, and the quantization of each layer, `params.txt`, line 6; the files are the user's, in `dsp_study/`). Script: `acam_dt.py`. The reference is the open-source flow of the trees, `HewlettPackard/nl-dpe`, folder `TCAD` (commit 4796f84; read 2026-11-25): `tree/tree.py` trains the trees, `models/utils/fuse.py` (class `ACAM`) is the ACAM model, `print_params` of `fuse.py` writes `params.txt`. A line of `params.txt` is: the layer, the function, the output scale $s$, the zero point $z$ (a real number, not an integer), the smallest and the largest output from the calibration of the model (PTQ; $s = (y_{max} - y_{min})/255$, $z = -y_{min}/s$), the bits, the code range (`pos`: codes 0 to 255); the output is $y = s\,(q - z)$ for the code $q$. The input range of a tree is the output range through the inverse function. The training data are 5000 points of $x$, evenly spaced over that range, with the code $\lfloor f(x)/s + z + 0.5 \rfloor$ in float32, clipped to the code range. The archive has one tree for each output bit, `dt_bit_k.npy`: the intervals $(lo, hi)$ of the input $x$ where bit $k$ is 1 (nan: no limit), one ACAM row for each interval; the ACAM model of `fuse.py` sets bit $k$ where $lo < x < hi$ in a row of the tree. The trees are fully grown (sklearn, no limit of rows): each threshold is the midpoint of two neighbouring training inputs. The bits are a Gray code, so bit 0 has 64 intervals and bit 7 has 1. The ACAM input $x$ is a real value (the analog output of the crossbar); the ACAM output is the 8-bit code $q$, and its real value $s\,(q - z)$ is the input of the next operation. The check: the training data regenerated from line 6 (`work/tmp/acam_check/regen.py`: each of the 5000 codes equal), the trees against the codes of `train_data.txt`, and $y$ of the trees against numpy $e^x$ in float64 on a dense grid of $x$ over the range of the training data, next to the ideal 8-bit code (the rule of the training data; its error is at most half an LSB). The errors are in output units and in LSBs of $y$. No change to the oracle, the simulator or the RTL. The result (2026-11-25): 128 ACAM rows; the trees give each of the 5000 training codes, and the training codes are the ideal codes. On $10^6$ points of $x$ from $-12.55$ to $3.78$ the code of the trees is the ideal code at 98.76 % of the points and 1 LSB away at the others (near a step); the largest $|y - e^x|$ is 0.154 (0.90 LSB; ideal 0.086, 0.50 LSB), the RMS error 0.035 for both. The 8-bit output sets the rest: $y = 0$ for $x < -2.46$ (62 % of the input range), and $y$ stays at 43.73 above $x = 3.78$. |
| D43 | The accuracy flow with the real form of the ACAM (the user, 2026-11-25 and 26: the ACAM takes a real value from the crossbar and gives an 8-bit code with a real value; "the same ACAM weights for the same functionality" in one head; the attention shapes of the study; the same input tensors for all the implementations; random weights now, real weights later; no training of trees). Script: `accuracy.py`; it replaces the form of D41 (same five wrappers, `Attention.run()`, the breakdown). **Inputs.** $X$ and the four weights are 8-bit signed codes with the step of the largest absolute value / 127, rounded to the nearest: the same codes for the five heads. The ground truth is the float64 head on the real $X$ and weights (D41). **Quantization points.** A head computes real values; a point keeps a value in the bits of the hardware. (1) The ADC of a crossbar (the ACAM in the identity form): a signed 8-bit code, step = the largest $\lvert x \rvert$ / 127, rounded to the nearest; one ADC for each projection, on the partial sum of each crossbar of $R$ rows. (2) The EXP table (the ACAM in the EXP form, or its CLB table in the DSP kernels): $e^x$ as an 8-bit code with the step $2^k/255$, rounded to the nearest; $k$ is a setting of each use, the smallest integer with $e^x \le 2^k$ (an offset of $k \ln 2$ at the input and a shift at the output); an input below $\ln(2^k/510)$ gives 0. (3) The LOG table: $\ln m$ of the magnitude code $m$ (1 to 127) of a digital value, as an 8-bit code with the step $\ln 127 / 255$; the step of the value adds $\ln(\mathrm{step})$ (an offset at the crossbar) or a shift; a zero operand gives a product of 0. (4) A shift: a digital value cut to $b$ bits with a power-of-two step, rounded to the nearest, saturated. (5) A shift for each row: the same, with the step of each row from the largest magnitude of the row (a leading-one detector). The shifts round to the nearest: in a DSP the accumulator starts at half a step, as in the full RTL (D39), so the rounding costs no logic. The draft RTL rounds down; with real values the bias of half a step adds up over the blocks of the carry, and in the projections it moves the scores of each key (seed 11, $d_{model}$ 128, $n$ = 2048, rounded down: $Y$ of `dpe`, `dsp-draft` and `hybrid-draft` at $-8.5$ to $-5.9$ dB, $O$ of their softmax alone at $-6.6$ to $-5.7$ dB). One EXP table and one LOG table serve all the uses in a head (the ACAM of the RTL has one EXP form and one LOG form); the CLB tables of the draft DSP kernels are the same two functions. **Calibration** (the rule of the PTQ of nl-dpe, D42: the range from the data): the first run of a head on the input sets the range of each point of kinds 1, 2 and 4 (the largest input); the second run on the same input gives the result. **The dataflow of each head** (the RTL's): `dpe`: the projections on crossbars (an ADC on each crossbar; a shift to 8 bits of the sum if $d_{model} > R$); $QK^\top$: LOG of $Q$ and $K$, the EXP of each sum (one product), its sign, the exact sum over $d$, the score to 8 bits by a shift; the online softmax over blocks of 16 keys: $p$ = EXP of $(s - m)/\sqrt{d}$ for $l$; the $PV$ DIMM: LOG of $V$, the EXP of $(s - m)/\sqrt{d} + \ln\lvert v \rvert$, its sign, the exact sum over the block; $l$ and $o$ to 7 and 8 bits with a shift for each row after each block; their carry $a\,l$ and $a\,o$ ($a = e^{(m_{old} - m)/\sqrt{d}}$) by EXP of the sum of $(m_{old} - m)/\sqrt{d}$ and the LOG of the mantissa; $O = \pm\,$EXP(LOG $\lvert o \rvert$ $-$ LOG $l$) with the two row shifts, then a shift to 8 bits. `dsp_draft`: the projections on DSPs with a shift to 8 bits; $QK^\top$ exact, a shift to 8 bits; the online softmax over blocks of 16 keys: $p$ and $a$ by EXP, $l = a\,l + \sum p$ and $o = a\,o + PV$ exact ($PV$ exact on the 8-bit $p$ and $V$), $l$ and $o$ to 7 and 8 bits with a shift for each row after each block; $O = $ EXP($-$LOG $l$) $o$ with the row shift, then a shift to 8 bits. `hybrid_draft`: the projections of `dpe`, the kernels of `dsp_draft` ($B_{kv}$ of D19). `dsp_full`: the projections on DSPs with a shift to 13 bits ($Q$, $K$) and 8 bits ($V$, $Y$); $QK^\top$ exact; the integer softmax of D39 and D40 (`ref.softmax`, its own exp unit) with the temperature $1/\sqrt{d}$ from the steps of $Q$ and $K$; $O$ of 16 bits. `hybrid_full`: the projections of `dpe`, $QK^\top$ exact, the softmax of `dsp_full` with $O$ of 8 bits. The 8-bit feed of a score difference saturates at $-128$ steps (as in the RTL). **Differences from the RTL** (the RTL keeps the placeholder forms of D41): the shifts of the RTL are constants for the placeholder units; here they are settings from the calibration. The RTL carries $l$ and $o$ between blocks in 7 and 8 bits with one shift for all the rows ($\gg \log_2 n$); with real values $l$ of a row is from 1 to $n$, and that shift sets $l$ of a row with a peak to 0 at large $n$; the model uses a shift for each row (a change of the RTL that a real ACAM needs). **Metrics.** The SQNR $10 \log_{10}\left(\sum Y^{*2} / \sum (Y - Y^*)^2\right)$ in dB of $Y$ (the main number), the cosine and the largest error / std (D41), and the SQNR of each layer (total and alone, D41). **Same accuracy.** At each shape and crossbar size the SQNR of $Y$ of `dpe` is the target. A DSP-only or Hybrid design meets it when its SQNR of $Y$ is at least the target; the ADP comparison takes the design that meets the target with the lowest ADP. **Checks** (`tb/test_accuracy.py`): with each point exact (no rounding, no saturation of the feed), `dpe`, `dsp_draft` and `hybrid_draft` give the float64 attention of their 8-bit $X$ and weights (the algebra of each dataflow); the full softmax gives `ref.core` bit for bit; each point at its limits. The crossbars: $128 \times 64$, $512 \times 128$ and $512 \times 256$ ($128 \times 64$ and $512 \times 256$ only since D45, 2026-11-28). **The result** (2026-11-27, random weights, seed 11, the 15 shapes: $n$ = 128 to 2048, $d_{model}$ = 128, 192 and 768, $d$ = 64; `work/logs/accuracy_sweep.log`, 122 s): the SQNR of $Y$ falls with $n$ for each head. `dpe` 24.5 to 25.9 dB at $n$ = 128 and 8.4 to 9.3 dB at $n$ = 2048; `dsp-draft` 26.0 to 27.5 and 20.9 to 21.1; `hybrid-draft` 25.6 to 28.0 and 20.6 to 24.1 (the best at $512 \times 256$, $B_{kv}$ = 32: fewer carries); `dsp-full` 27.5 to 31.0 at each $n$ (its 8-bit inputs set the error; its softmax alone is above 57 dB); `hybrid-full` 22.9 to 25.0 at $n$ = 128 and 8.9 to 18.4 at $n$ = 2048. `dsp-draft`, `dsp-full` and `hybrid-draft` meet the target of `dpe` at each of the 45 points (shape and crossbar); `hybrid-full` is below it at 28 points. The causes: the softmax of `dpe` multiplies $l$ and $o$ by $a$ in the log domain in each block (no multiplier), through the one LOG table; a mantissa with its top bit set uses only $\ln 64$ to $\ln 127$ of that table, about 1 % for each carry, and the errors of neighbouring blocks have the same sign (at $n$ = 2048, $d_{model}$ = 128, with the rest of its softmax exact: the LOG table alone gives 13.0 dB, each other point 23.8 dB or more). `hybrid-full` gives $O$ in units of the step of $V$ in 8 bits (D39); on this data $O$ is 5 % ($n$ = 2048, $d_{model}$ = 768) to 17 % of $V$, so its softmax alone is at 9.1 dB there. On random weights the attention is near uniform and $O$ is the small remainder of many terms of both signs; real weights will change the numbers. |
| D44 | The accuracy page (the user, 2026-11-27: how each implementation behaves with $d_{model}$ and $n$; when the implementations have the same accuracy, so that the ADP comparison is valid only between implementations with statistically equivalent or similar accuracy; how far each implementation is from the float64 reference, in %; plain words, no new terms). Script: `scripts/accuracy_page.py` writes `results/accuracy.html` from the records of `accuracy.py --json`. **Inputs**: 8 sets of random inputs and weights (the seeds 11, 13, 17, 19, 23, 29, 31 and 37 of `data()`, D41) at the 15 shapes and the 3 crossbar sizes of D43. **Distance from the reference**: the relative error $\lVert Y - Y^* \rVert / \lVert Y^* \rVert$ in % (D41; 0 % is the float64 output), its mean over the 8 sets and its smallest and largest value. **Similar accuracy** (revised again 2026-11-27, the user: show whether the errors of `dpe`, `dsp-draft` and `hybrid-draft` against the reference are close enough to take their accuracy as similar for this one-head evaluation; then the ADP comparison makes sense; if one error is much higher, as `dpe` at $n$ = 2048, the ADP comparison is not needed): for each shape and crossbar size, the ratio of the largest to the smallest of the three mean errors. Similar accuracy: the ratio is at most a limit, 2 by default (a factor of 2 in the error is the change that one bit of precision gives); the page lets the reader set the limit. Above the table, one sentence says what the % is. The table also shows the errors of `dsp-full` and `hybrid-full` (the user, 2026-11-29); the ratio stays over `dpe`, `dsp-draft` and `hybrid-draft`. **Error precision bits** (the user, 2026-11-29): the table shows $\log_2$ of the ratio, named "error precision bits": one more bit halves the rounding step, so a ratio of $2^k$ is like $k$ bits less precision (1 bit = a ratio of 2, the limit; the reader sets it in bits). Bullets in plain words above the table explain this, and a note marked * above the DeiT-T rows reads the value of BERT-Tiny at $n$ = 128 as an example. The page shows the figure of the distance from the reference, this table and the table of all values. **One synthesis at $n$ = 2048** (the user's question): the depths of the FIFOs and memories hold values and do not change them. The constants of the full softmax that follow from $N$ (`LN`, `SO`, `FS`, `LCB`) do change (at $n$ = 128: 7, 5, 27, 17 for $N$ = 128 and 11, 9, 24, 14 for $N$ = 2048); with the keys above $n$ masked (lowest score, $V$ = 0), `dsp-full` at $n$ = 128, $d_{model}$ = 128 gives 426 of 8192 codes of $O$ 1 LSB away (of values up to 6392), and the relative error of $Y$ is equal to two decimals for both full heads at $n$ = 128, 512 and 2048, $d_{model}$ = 128 and 768 (`work/tmp/acc_n2048_cfg.py`). The draft and DPE models of D43 use a shift for each row, with no constant from $n$. |
| D45 | The accuracy flow on real weights and real inputs (the user, 2026-11-28: the shapes come from real models; take their weights; the same weights and the same inputs go to the float64 reference and to each implementation; then the error of each implementation, for each shape or aggregated). The user's decisions: real $X$; the native lengths of each model; the weights in plain attention (no rotary embedding, no mask, the first of the shared K and V heads); the first head; no bias. **Models** (each has heads of $d$ = 64; the names on Hugging Face): $d_{model}$ 128 BERT-Tiny (`google/bert_uncased_L-2_H-128_A-2`), 192 DeiT-T (`facebook/deit-tiny-patch16-224`), 256 BERT-Mini (`google/bert_uncased_L-4_H-256_A-4`), 384 DeiT-S (`facebook/deit-small-patch16-224`), 576 SmolLM-135M (`HuggingFaceTB/SmolLM-135M`; MobileLLM-125M is gated), 768 BERT-base (`google-bert/bert-base-uncased`). **Lengths**: BERT $n$ = 128, 256 and 512 (512 positions); DeiT $n$ = 197 (196 patches and the class token); SmolLM $n$ = 128 to 2048. **Revised 2026-11-28** (the user: the lengths up to 2048 for each model; the crossbars $128 \times 64$ and $512 \times 256$ only): BERT also $n$ = 1024 and 2048, DeiT also $n$ = 512, 1024 and 2048. Above the native length, $X$ of a run joins the $X$ of several inputs of the native length (consecutive windows of 512 tokens, each with its `[CLS]` and `[SEP]`; or several images of 197 tokens, each of a new class) and is cut to $n$: each token is real, the sequence is not. The page shows these points as the others (the user, 2026-11-29). **The head**: layer 0, head 0: $W_q$, $W_k$, $W_v$ are the first 64 output columns of the query, key and value projections, $W_o$ the first 64 input rows of the output projection of the attention; the biases are left out, in the reference too. **The input** $X$: the tensor at the input of the query projection of layer 0 (after the embeddings and the norm before the attention, where the model has one), recorded by a hook while the model runs in float32 in PyTorch; 8 runs for each shape: 8 windows of $n$ tokens of the WikiText-2 test text (BERT: with its `[CLS]` and `[SEP]` tokens), or 8 validation images of ImageNet-100 (`clane9/imagenet-100`, public, parquet; Imagenette needs a loader script that the datasets library does not run) of 8 classes. The script checks each record: $XW$ plus the bias of the model is the model's own $Q$, $K$ and $V$ of head 0. **Files**: the environment `dsp_study/.env/` (torch for the CPU, transformers, datasets, pillow); the models, the datasets and the recorded heads in `dsp_study/model_utils/` (`hf/`: the Hugging Face cache; `heads/<model>_n<n>.npz`: `X` of the 8 runs and the four weights); the two folders are not in git. Scripts: `scripts/real_heads.py` (in the environment) records the heads; `accuracy.py --heads` runs the five implementations on them (numpy only). **$n$ = 197**: `dpe` and the draft heads take 197 keys (a last block of 5 keys); the full softmax needs a power of two, so its keys go to 256 with the lowest score and $V$ = 0 for the keys above $n$ (their weight is exactly 0: D44). The metrics, the 8-bit inputs and the calibration are those of D43; the page of D44 shows these results (a panel for each model). **The result** (2026-11-28; 16 recorded heads, 8 runs each; `work/accuracy_real/`; the check of each record: $XW$ against the model at $2 \cdot 10^{-6}$ or less with the models in float32; SmolLM is stored in bfloat16). The mean relative error of $Y$ at $128 \times 64$: `dpe` 4.3 % to 11.1 % at $n \le 1024$ and 50.3 % at SmolLM $n$ = 2048; `dsp-draft` 3.5 % to 13.1 %; `hybrid-draft` 3.3 % to 13.0 %; `dsp-full` 2.3 % to 9.6 %; `hybrid-full` 2.6 % to 20.5 %. The ratio of the largest to the smallest error of `dpe`, `dsp-draft` and `hybrid-draft`: 1.04 to 1.78 at 15 of the 16 shapes at $128 \times 64$ (1.04 to 2.03 at $512 \times 256$), and 3.87 to 4.52 at SmolLM $n$ = 2048 (the log-domain carry of `dpe` over 128 blocks, D43). In each BERT model the error of `dpe` grows with $n$ faster than that of the drafts (ratio 1.33 to 1.63 in BERT-Tiny, 1.10 to 1.24 in BERT-base). SmolLM has the highest errors for each implementation (8.6 % or more): the largest $\lvert x \rvert$ of its $X$ is 18.8 times the standard deviation (7.3 in BERT-Tiny), so the 8-bit step of $X$ is 0.15 of the standard deviation ($X$ at 27.9 dB, $V$ at 23 dB) for all of them; `hybrid-full` is the lowest there (12.6 % to 20.5 %), because its $O$ has 8 bits in the step of $V$. **With the lengths to 2048** (28 recorded heads; the points above the native length join the inputs): at $n$ = 2048 the error of `dpe` is 15.7 % (BERT-Tiny), 15.9 % (DeiT-T), 19.9 % (BERT-Mini), 26.1 % (DeiT-S), 22.4 % (BERT-base) and 50.3 % (SmolLM); the errors of the draft heads also grow with $n$ (their carry in 7 and 8 bits over $n/B_{kv}$ blocks): `dsp-draft` 10.9 % to 24.0 %; `dsp-full` stays at 2.2 % to 12.5 %. The ratio of the largest to the smallest error of `dpe`, `dsp-draft` and `hybrid-draft` is at most 2 at 27 of the 28 shapes at $128 \times 64$ (all but SmolLM $n$ = 2048, 3.87) and at 21 of 28 at $512 \times 256$, where `hybrid-draft` has $B_{kv}$ = 32 (half the carries) and a lower error: above 2 at BERT-Tiny $n$ = 1024 and 2048 (2.08, 2.11), BERT-Mini $n$ = 512 to 2048 (2.03 to 3.41), BERT-base $n$ = 2048 (2.47) and SmolLM $n$ = 2048 (4.52). |
| D46 | The floor, the added error and the INT8 yardstick (**the yardstick is removed**, the user, 2026-11-29, after its result below; the page and `accuracy.py` have the floor and the added error only) (the user, 2026-11-29: the errors of the full and the draft heads look close because all start from the same 8-bit inputs; use the added error and a yardstick). **Floor** (revised 2026-11-29, the user: each design reads and writes 8 bits, so the floor has the 8-bit output too): the relative error of the float64 head that reads the 8-bit $X$ and weights (`q8`, D43) and rounds its $Y$ to 8 bits (`q8`), against the float64 head on the original ones, for each run; nothing else is rounded (the first form, 2026-11-29, had no rounding of $Y$). A design with an added error at most the floor loses at most 0.5 bit ($e \le \sqrt{2} f$). All the implementations start from these 8-bit values, so on average none is closer to the reference. **Added error** of an implementation in a run: $\sqrt{\max(e^2 - f^2, 0)}$ with $e$ its relative error and $f$ the floor of the run (independent errors add as squares); the page shows its mean over the runs in % in place of the error. **INT8 yardstick**: the common 8-bit form of a head in ML quantization: each tensor between two operations is 8 bits with the step of its largest absolute value, rounded to the nearest ($X$, the four weights, $Q$, $K$, $V$, $O$ and $Y$ signed, `q8`; $P$ unsigned, step = the largest $P$ / 255); the matrix products sum exactly; the softmax computes in float64 on the exact scores. Its added error is the yardstick; for `dpe`, `dsp-draft` and `hybrid-draft` the page shows the bits above it: $\log_2$(the largest of their added errors / the added error of INT8). The error precision bits (D44) use the added errors. Script: `accuracy.py` (`floor()`, `int8_head()`; `--base` writes only the records of the floor and INT8, `work/accuracy_real/<model>_n<n>_base.json`); `scripts/accuracy_page.py`. Published work reports INT8 BERT models within about 1 point of the task accuracy of float at their native lengths; the yardstick is that accuracy class only there. **The result** (2026-11-29, 28 recorded heads, `work/accuracy_real/*_base.json`): the floor is 1.4 % to 2.8 % (BERT, DeiT) and 7.1 % to 7.7 % (SmolLM). The added error of INT8 is stable in DeiT-T (1.8 %), BERT-base (2.3 % to 2.7 %) and SmolLM (3.2 % to 4.4 %), and grows with $n$ in BERT-Tiny (3.3 % at $n$ = 128, 12.4 % at 512, 32.9 % at 2048), BERT-Mini (2.2 % to 17.9 %) and DeiT-S (3.9 % to 62.8 %): one step for all of $P$ (the largest $P$ / 255) sets each small $P$ to 0 when a row has a peak and other rows are spread over many keys. There the bits above INT8 are below 0. At $128 \times 64$ the error precision bits on the added errors are at most 1 at 26 of 28 shapes (above: SmolLM $n$ = 2048, 2.26; BERT-Mini $n$ = 1024, 1.00). |
| D47 | The Pareto dominance of ADP and accuracy (the user, 2026-11-29: the floor as a margin of "equivalent" is not a standard; the error is continuous and a larger error is always worse; add a Pareto dominance figure, with short bullets in plain words). The standard comparison of cost and accuracy needs no margin: design A dominates design B when A is not worse in ADP and not worse in error, and better in one of them. **Data**: the ADP of the draft heads (`results/attention_sweep.csv`, `adp_tiles_us`: DPE-based = `dpe`, DSP-only = `dsp-draft`, Hybrid = `hybrid-draft`) at the crossbars $128 \times 64$ and $512 \times 256$, and the added error of D46 at the same model ($d_{model}$) and $n$; 26 shapes (DeiT has no ADP point at $n$ = 197). **Figure**: a panel for each model and crossbar, for one $n$ at a time (buttons for $n$ above the panels; first $n$ = 512, which each model has; revised 2026-11-29, the user: the lines of all $n$ in one panel are too crowded). A panel has three points: `dsp-draft` and `hybrid-draft` at $x$ = its ADP / the ADP of `dpe` and $y$ = its added error / the added error of `dpe` (both $\log_2$ axes), and `dpe` at (1, 1). `dpe` is at (1, 1) at each $n$, because each design is divided by `dpe` at the same $n$; so the panel gives the values of `dpe` (added error, ADP) under its title. Lower left: the design dominates `dpe`; upper right: `dpe` dominates it; upper left and lower right: a trade-off (one is cheaper, the other is more accurate), which only the error that the task accepts can decide. For each crossbar the page counts each verdict at the selected $n$ and over all $n$. A model with no ADP point at the selected $n$ keeps its panel, with a note and no points. Script: `scripts/accuracy_page.py`. |
| D48 | Chart 4 text (the user, 2026-11-29: the legend of chart 4 is "too weird, too much, too confusing"; which line is which?). Above chart 4, a table of the three heads: where the projections and the attention core run, and the crossbar of each head (DSP-based none, Hybrid-based $R \times 64$, DPE-based $R \times C$). The legend keeps a short name and its formula for each line (D37), as one head over another ("Hybrid-based ÷ DSP-based"), with no `ADP(...)` and no crossbar; one line says that each value is the ADP of one head ÷ the ADP of the other, lower is better. The tooltip keeps the formula with the crossbars of the point. The y axis and the head names stay (D37). Line names (the user, 2026-11-29: "Projections" read as the projections alone; each value is of whole heads): "Projections to crossbars", "Attention core to crossbars", "Both (DPE-based)"; the last legend line says that each value is of whole heads, and that below 1 the change saves ADP and above 1 it costs ADP. |
| D49 | The accuracy page gets a table of the bits at each stage of the five heads, side by side (the user, 2026-11-29: "the precision of each stage: projection weights, input precision, output precision, accumulated precision ... compact and short"). Revised the same day (the user: "too detailed"): five rows, the projections, $QK^T$, the softmax, $PV$ and the output projection; each cell is input bits → output bits; the first column is the float64 reference, the second the floor of D46 (8 bits in, float64 inside, 8 bits out; the user, 2026-11-29). The softmax gives $P$ (the `dpe` head gives $\log P$); $PV$ gives $O$ = $PV$ ÷ the row sum of $P$. The widths of the full heads come from `dsp/full_precision/ref.py`; the others are of the Python model of `accuracy.py`. A test compares each cell with the model objects and checks that the input of each stage is the output of the stage before it. Script: `scripts/accuracy_page.py`. |
| D50 | Chart 3 gets a second figure: the ratios of the throughput per area on a linear axis (the user, 2026-12-03: the gap of the Hybrid head to the DSP-only and DPE-based heads looks constant on the log axis; "add the ratio chart on a linear axis"). The layout of chart 3: one row for each crossbar, one panel for each $d_{model}$, $n$ on the x axis. Two lines: Hybrid ÷ DSP-only = ADP of DSP-only ÷ ADP of Hybrid, and Hybrid ÷ DPE-based = ADP of DPE-based ÷ ADP of Hybrid; a line at 1×; one y scale for each row, from 0. The tooltip gives the ratio as tiles ratio × cycles ratio × Fmax ratio (`head_sweep.pair`). A point with a missing value has no mark. It is a figure of chart 3, so the numbers of charts 4 and 5 stay. Script: `scripts/page.py`. |

## 10. Results (2026-11-20)

The last seed ended on 2026-11-20 at 02:14. Each of the 78 points has three seeds of one source text: 232 valid seeds
and the two failed seeds that D24 and D27 accept. The Fmax of a point is the mean of three seeds, with two
exceptions: Hybrid 768, $512 \times 128$ (seeds 11 and 17, D24) and DPE-based 576, $512 \times 128$ (seeds 11, 13 and
the extra seed 19, D27). The tiles and the Fmax come from these VTR builds at $n = 2048$. The cycles come from the
legacy simulator (DPE-based) and from `scripts/dsp_cycles.py` (Hybrid, DSP-only). The cycles at $n < 2048$ are
estimates (R4).

- Tables: `results/attention_o_n2048.csv` (78 points), `results/attention_sweep.csv` (390 rows, all ok: the gain,
  its seed range and its two parts).
- Page: `results/dpe_vs_dsp.html`, artifact `B7NRWjkF4TYCG8gq9gKWvw`, version 56. Chart 1 is the win map: the gain at
  each crossbar, $d_{model}$ and $n$. Chart 2 answers the two questions below: (a) the gain against $d_{model}$, a band
  over $n$; (b) the break-even map, the region of $d_{model}$ and $n$ where the DPE-based head is better. Chart 3 is
  the FLOPs share and the throughput per area (D31). Chart 4: the normalized ADP of the projections, the
  attention core and the DPE-based head (D36, D37, reading 10). Chart 5: the throughput density of the attention core against $C$ (D33).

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
10. **Why the DPE-based head wins at a large $d_{model}$: projections against the attention core (D34, chart 4;
    2026-11-23).** The gain is the projection effect × the core effect (section 4), from the builds and the cycle runs.
    - Projection effect (Hybrid $R \times 64$ over DSP-only): 2.67 to 33.1, above 1 at each point. Area 2.70 to 10.71:
      the DSP projections take $Q \cdot d_{model}$ DSPs (1,024 to 6,144) and their weights in BRAM; DSP-only less
      Hybrid $128 \times 64$ is +8,602 tiles at $d_{model}$ 128 and +50,698 at 768. Cycles 1.73 to 1.82 at $n = 128$,
      1.06 at $n = 2048$. Clock 0.89 to 2.28: the DSP-only Fmax falls from 113 to 114 MHz ($d_{model}$ 128, 192) to 51
      to 89 MHz ($d_{model}$ 256 to 768); the Hybrid $R \times 64$ heads, with the same core, keep 99 to 122 MHz.
    - Core effect (DPE-based $R \times C$ over Hybrid $R \times 64$): 0.05 to 0.26, below 1 at each of the 180 points.
      At $C = 64$: 0.15 to 0.26; area 0.22 to 0.25, cycles 0.94 ($n = 128$) and 0.75 ($n = 2048$), clock 0.90 to
      1.12. At $512 \times 128$ and $512 \times 256$ the crossbar core takes fewer cycles (×0.96 to 1.44 and ×1.17
      to 2.82) but its area (×0.13 to 0.14 and ×0.07) and its clock (×0.75 to 0.91 and ×0.57 to 0.74) cost more:
      0.09 to 0.18 and 0.05 to 0.14.
    - The crossbar core is +15,574 to +15,673 tiles at $128 \times 64$ (DPE-based less Hybrid), the same at each
      $d_{model}$. Almost all of it is CLB logic (+15.7 k CLBs): its 215 crossbars (1,290 tiles) are about the 289 DSPs
      of the DSP core (1,156 tiles).
    - In normalized ADP (DSP-based = 1, D36, D37, chart 4): projections ×0.030 to ×0.37; attention core
      ×3.8 to ×6.7 at $C = 64$ (up to ×20 at $512 \times 256$); the DPE-based head, their product, ×0.13 to
      ×4.1. The head is below 1 where the projections cut more than the core adds. At $128 \times 64$ and
      $n = 2048$ the core adds about ×5 at each $d_{model}$ and the projections cut from ×0.37 to ×0.056, so the head
      crosses 1 between $d_{model}$ 192 and 256. Along $n$ both parts raise the head: the cycle ratio of the
      projections goes from about ×0.55 to ×0.94, and at $C = 64$ that of the core from ×1.06 to ×1.33.
11. **The attention core alone (D33, chart 5; the core area is an estimate).**
    - Attention core at $n = 2048$ (D33; the core area is an estimate). Throughput at $R = 512$: DPE-based 159, 271
      and 436 GOPS at $C$ = 64, 128 and 256; Hybrid 205, 394 and 634; DSP-only 220. One job of the crossbar core
      takes 180 to 187 cycles at each $C$ (16 keys of $S = C$ query rows; the legacy simulator), so its throughput
      grows with $C$. The DSP core has $Q = C/8$ lanes, so its throughput grows with $C$ too.
    - Throughput density of the core, in GOPS per 1k tiles: DPE-based 5.9 to 7.6 at the six crossbars; Hybrid
      41 to 57; DSP-only 43. The DSP core keeps its density at each width: its DSPs grow with its lanes (289, 577 and
      1,089 DSPs at $Q$ = 8, 16 and 32). The crossbar core is 5 to 9 times lower than the DSP core at each crossbar.
      Most of its area is CLBs (the DPE-based head is 87 to 89 % CLBs). Core areas: DPE-based 20,568 to 73,858
      tiles; Hybrid 4,910 to 12,065; DSP-only 5,076, which agrees with the Hybrid core at $C = 64$ (the same $S$
      and $Q$).
