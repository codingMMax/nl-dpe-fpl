# DSE stage 2 plan

Written 2026-11-04. Steps 0 to 3 are done; step 3 ended 2026-11-06 00:41 (`work/stage2/run_flex.log`). Every
hardware number is an estimate counted from stage 1's VPR results, unless it names a stage-2 run.

**On hold after step 3 (user, 2026-11-05).** Steps 4 to 6 wait for a new design of the flow. One attention head takes
18k CLBs on a $C = 64$ tile and 33k on a $C = 128$ tile; the largest benchmark, LU64PEEng, takes 11k. An FPGA that holds
one head at every level is 290×290 at the least, and there each benchmark alone uses at most 21 % of its scarcest
resource. So its Fmax barely moves with the level: step 3 measured $F$ between 0.96 and 1.01 on all 25 files, and
one level's $F$ does not rank the tiles (step 3's status).

## Questions

Stage 1 ranked crossbar sizes one workload at a time. Stage 2 fixes one FPGA and asks how much of it should be DPE tiles.

- **Q1.** For each DPE tile, which share of the FPGA area balances DL speed and flexibility?
- **Q2.** Across the tiles, each at its best share, which one or two are best?

Each FPGA file (one arch XML) gives one point, $(1 - F,\ T)$, where $F$ is FlexScore and $T$ is the time per inference.
Lower is better on both axes. There is no combined score. A point is on a Pareto front if no other point in the set is
at least as low on both axes and lower on one.

- Q1 is answered by the front of each tile's 5 points.
- Q2 is answered by the front of all 25 points. The tiles with points on it are the best.

## Fixed inputs

**Tiles.** The top 5 of stage 1's cross-family ADP ranking. A band is $W$ adjacent columns filled with $315/H$ DPE tiles.

| Tile | Footprint $W \times H$ (cells) | DPE tiles at 5 / 10 / 15 / 20 / 25 % |
|---|---|---|
| 512×64 | 2×9 | 280 / 560 / 840 / 1,120 / 1,400 |
| 256×64 | 2×5 | 504 / 1,008 / 1,512 / 2,016 / 2,520 |
| 256×128 | 3×5 | 315 / 693 / 1,008 / 1,323 / 1,638 |
| 512×128 | 2×9 | 280 / 560 / 840 / 1,120 / 1,400 |
| 128×64 | 2×3 | 840 / 1,680 / 2,520 / 3,360 / 4,200 |

**FPGA.** Every file is a 317×317 grid: 315×315 interior cells, I/O on the edge, empty corners. The column pattern is
stage 1's template without its DPE column: a memory column at $x = 2 + 16k$ and a DSP column at $x = 6 + 16k$ for
$k = 0 \ldots 19$, CLB columns elsewhere. The original has 275 CLB, 20 DSP and 20 memory columns: 86,625 CLBs, 1,560 DSPs,
3,140 memory blocks and no DPE tile.

A DSP is 4 cells tall and a memory block 2, so a DSP column holds 78 DSPs and a memory column 157 blocks. The 3 cells a
DSP column cannot fill and the 1 cell a memory column cannot fill stay empty, as in VTR's flagship architecture
(`k6_frac_N10_frac_chain_mem32K_40nm`). Stage 1's auto layout turns such cells into CLBs; on this grid that would add 80
CLBs to the original. A band has no such cells, because 315 divides by the tile heights 3, 5 and 9.

**Levels.** 5, 10, 15, 20 and 25 %. A level $L$ is the target share of the interior cells given to DPE tiles. One cell is
one unit of area, as in stage 1's area model. 5 tiles × 5 levels plus the original make 26 files.

**Column rule.** For a tile $W$ columns wide at level $L$, with $\mathrm{round}$ rounding half up:

1. Take $n_D = \mathrm{round}(20L)$ DSP columns and $n_M = \mathrm{round}(20L)$ memory columns. Each one forms a band with
   the $W - 1$ CLB columns to its right.
2. Add $n_C$ bands of $W$ CLB columns, so the CLB columns taken come as close to $275L$ as whole bands allow:

   $$n_C = \mathrm{round}\left(\frac{\mathrm{round}(275L) - (W - 1)(n_D + n_M)}{W}\right)$$

3. Place the bands one at a time: DSP bands, then memory bands, then CLB bands. A slot is a free DSP column or a free
   memory column with $W - 1$ free CLB columns to its right, or $W$ adjacent free CLB columns. Each band takes the slot
   of its kind whose centre is farthest from the centre of every earlier band and from both edges of the interior. A tie
   goes to the slot nearest the chip's centre, then the leftmost.
4. Each level keeps the previous level's bands and adds new ones.

The four 2-wide tiles get the same columns at every level. No two bands touch. The rule gives:

| | 5 % | 10 % | 15 % | 20 % | 25 % |
|---|---|---|---|---|---|
| Bands, 2-wide tiles | 8 | 16 | 24 | 32 | 40 |
| Bands, 256×128 | 5 | 11 | 16 | 21 | 26 |
| Real DPE share, 2-wide tiles | 5.08 % | 10.16 % | 15.24 % | 20.32 % | 25.40 % |
| Real DPE share, 256×128 | 4.76 % | 10.48 % | 15.24 % | 20.00 % | 24.76 % |
| CLBs left, 2-wide tiles | 82,215 | 77,805 | 73,395 | 68,985 | 64,575 |
| CLBs left, 256×128 | 82,530 | 77,490 | 73,395 | 69,300 | 65,205 |
| DSPs left | 1,482 | 1,404 | 1,326 | 1,248 | 1,170 |
| Memory blocks left | 2,983 | 2,826 | 2,669 | 2,512 | 2,355 |

**FPGA files.** A level's file is stage 1's arch XML of that tile, `dse/vtr/arch/nl_dpe_<R>x<C>_auto.xml`, with only its
`<layout>` block replaced. The new block is one fixed layout, named `stage2`, of 317×317: the I/O edge, the empty
corners, a CLB fill, then one `<col>` line per DSP column, memory column and DPE band. `original.xml` is the 512×64 file
with no DPE band. The five stage-1 XMLs differ only in the DPE tile and its block, so the benchmarks see the same FPGA
whichever of them the original starts from.

**DL workload.** Copies of one attention head, with stage 1's RTL unchanged. Each copy serves its own inference.

| Shape | Domain | $n$ | $d_{model}$ | $d$ |
|---|---|---|---|---|
| ViT-B/16 | vision | 256 | 768 | 64 |
| BERT-Tiny | language | 128 | 128 | 64 |
| JetFormer-JetClass | jet tagging | 128 | 128 | 16 |

ViT-B/16 and BERT-Tiny have the same $d$ and different $d_{model}$. BERT-Tiny and JetClass have the same $n$ and
$d_{model}$ and different $d$. One head's crossbars, CLBs, memory blocks and latency on each tile come from stage 1's
table, `dse/results/stage1/new/attn_priced_results_new.csv`.

**Flexibility workload.** Four VTR benchmarks, each run alone: LU32PEEng, mcml, LU64PEEng and stereovision2, from VTR's
`vtr_flow/benchmarks/verilog/`. Each benchmark uses one netlist on all 26 files, so any Fmax difference comes from the
FPGA.

**VTR runs.** The tools and settings are stage 1's (`dse/vtr/vtr_dse.py`).

- **Synthesis,** once per benchmark: `run_vtr_flow.py` on `original.xml`, ending after ABC.
- **A run** is VPR (pack, place, route) of one benchmark on one file with one seed: seeds 11, 13 and 17, channel width
  300, the layout `stage2`, and stage 1's clock constraint (every clock at period 0; I/O paths are not timed).
- **A run's status** is `ok`, `no_fit` (VPR finds the file too small for the benchmark), `unroutable` (no routing at
  channel width 300) or `error` (the tool failed for another reason, such as memory). An `error` is not a result; the run
  is repeated.
- **A seed counts** when its status is `ok`, its Fmax is above 0, and VPR's block counts for the file equal the file's
  row of `fpga_table.csv`.

## Metrics

**Copies.** For shape $s$ on one file, with $b_s$, $c_s$ and $m_s$ one head's crossbars, CLBs and memory blocks on that
tile:

$$k_s = \min\left(\left\lfloor \frac{\text{DPE tiles}}{b_s} \right\rfloor,\ \left\lfloor \frac{\text{CLBs}}{c_s} \right\rfloor,\ \left\lfloor \frac{\text{memory blocks}}{m_s} \right\rfloor\right)$$

Pins do not limit the copies, because the copy wrapper (step 5) shares them.

**Time per inference.** With $t_s$ one head's stage-1 latency on that tile (its cycles ÷ its stage-1 Fmax):

$$T = \left(\prod_{s} \frac{t_s}{k_s}\right)^{1/3}$$

**FlexScore.** With $f_b$ benchmark $b$'s Fmax on the file and $f_b^0$ its Fmax on the original:

$$F = \left(\prod_{b} \frac{f_b}{f_b^0}\right)^{1/4}$$

Each Fmax is the mean of the seeds that count ("VTR runs" above). A benchmark whose seeds all end `no_fit` or
`unroutable` has $f_b = 0$, which makes $F = 0$. A file with a run missing or in `error` has no $F$ until that run is
done.

## Steps

Scripts and arch files go in `dse/stage2/`. Tables, plots and the results page go in `dse/results/stage2/`. Netlists, VTR
runs and logs go in `work/stage2/`. Every script ships with tests. A step marked "your go" starts only on the user's
explicit go and runs in the background. Steps 3 and 5 do not depend on each other.

### Step 0: split `dse/` by stage

- **Runs:** none.
- **Work:** Move stage 1's files into `dse/stage1/` and `dse/results/stage1/`, then fix the paths inside `dse/`.
  `space.py`, `smoke.sh` and `vtr/` stay at the top, because code and docs outside `dse/` use them. No file outside
  `dse/` changes.
- **Deliverables:**
  - The folders `dse/stage1/`, `dse/stage2/`, `dse/results/stage1/` and `dse/results/stage2/`.
  - `dse/README.md`: a short index of the stages.
- **Done when:** `bash dse/smoke.sh` passes.

### Step 1: build the FPGA files

- **Runs:** none.
- **Work:** Generate the 26 files by the column rule.
- **Deliverables:**
  - `dse/stage2/space.py`: stage 2's fixed inputs, defined once.
  - `dse/stage2/gen_arch.py`: the generator.
  - `dse/stage2/arch/`: the 26 arch XMLs, `original.xml` and `<tile>_<level>.xml`, for example `512x64_05.xml`.
  - `dse/results/stage2/fpga_table.csv`: one row per file with bands, real share, DPE tiles, CLBs, DSPs and memory blocks.
- **Done when:** the table equals the numbers in this plan, and every level keeps the previous level's bands.
- **Status:** done 2026-11-04. `python3 dse/stage2/gen_arch.py --self-test` passes (204 checks), and `--check` finds the
  26 files and the table equal to the generator's output. The check builds each file's grid by VPR's layout rules and
  compares it with the file's row. VPR itself has not read the files yet; step 2's run compares its device report with
  the table.

### Step 2: size the benchmarks

- **Runs:** VTR, on the user's go (given 2026-11-04): 4 syntheses, 4 packs and 1 full run.
- **Work:** Synthesize the four benchmarks and pack each on `original.xml`. Then run the one with the most CLBs through
  VPR once on `original.xml` with seed 11, timed. That run is the first of step 3's 312.
- **Deliverables:**
  - `dse/stage2/run_flex.py`: the driver of steps 2 and 3 (`size`, `gate`, `sweep`, `tables`).
  - `work/stage2/netlists/<benchmark>/synth/<benchmark>.abc.blif`: one netlist per benchmark, used unchanged in step 3.
  - `dse/results/stage2/benchmark_sizes.csv`: per benchmark its CLBs, DSPs, memory blocks, I/O pads and clocks, and
    whether it fits every file.
  - `dse/results/stage2/run_cost.md`: the time and peak memory of the timed run, and the estimated total for step 3.
- **Done when:** the sizes show that every benchmark fits every 5 % and 10 % file. If one does not, stop and report it. A
  benchmark that does not fit at 15 % or above stays in the sweep and scores 0 there.
- **Gate to step 3** (user, 2026-11-04: step 3 starts without a further go if step 2 meets the projection). All must
  hold:
  1. Every benchmark synthesizes and packs, and has one clock, so its Fmax is VPR's one final Fmax.
  2. VPR's block counts for `original.xml` equal its row of `fpga_table.csv`.
  3. Every benchmark fits all 26 files.
  4. The timed run ends `ok` and counts.
  5. Step 3's estimated wall time is at most 72 h: the runs left × the timed run's time ÷ the runs the memory budget
     holds at once.
  6. The sizes are near the projection: each benchmark's CLBs are between half and twice its estimate (5,600 for
     LU32PEEng, 5,000 for mcml, 11,000 for LU64PEEng, 1,300 for stereovision2), and stereovision2 uses DSPs.
- **Status:** done 2026-11-05 01:23; every criterion of the gate holds. The numbers are in `benchmark_sizes.csv` and
  `run_cost.md`.
  - **Sizes** on `original.xml`, from the packs, as CLBs / DSPs / memory blocks / I/O pads: LU32PEEng
    5,806 / 32 / 275 / 216, mcml 6,047 / 97 / 294 / 392, LU64PEEng 11,170 / 64 / 555 / 216, stereovision2
    1,265 / 200 / 0 / 331. Each has one clock. The CLBs are 1.04, 1.21, 1.02 and 0.97 times the estimates.
  - **Fit:** LU64PEEng, the largest, takes 12.9 % of the original's CLBs and 17.3 % of the smallest file's.
  - **VPR's device report** for `original.xml` equals the table: 86,625 CLBs, 1,560 DSPs, 3,140 memory blocks and
    10,080 I/O pads.
  - **The timed run** (LU64PEEng, seed 11) ends `ok`: Fmax 12.31 MHz, 2,849 s, peak 13.06 GiB. Packing takes 1,961 s
    of it, building the FPGA and the router's lookahead 360 s, placement 429 s and routing 64 s.
  - **Step 3's estimate** is 49 h: 311 runs × 2,849 s ÷ 5 at once. It is an upper limit, because the other three
    benchmarks pack in 21–716 s.

### Step 3: run the flexibility benchmarks

- **Runs:** VTR, in the background: 26 files × 4 benchmarks × 3 seeds = 312 runs. It starts when step 2's gate holds.
- **Work:** `run_flex.py sweep` runs every (file, benchmark, seed) that has not finished, so it can resume after a stop.
  Several run at once, as many as the memory budget holds: stage 1's memory gate, with 16 GiB kept free for other users.
- **Deliverables:**
  - `work/stage2/flex/<file>/<benchmark>/s<seed>/`: one folder per run. `work/stage2/run_flex.log`: one line per event.
  - `dse/results/stage2/flex_runs.csv`: 312 rows with file, benchmark, seed, status, whether the seed counts, Fmax, the
    benchmark's block counts, and the run's time and peak memory.
  - `dse/results/stage2/flexscore.csv`: 25 rows with each benchmark's Fmax ratio, $F$, and the seed spread (the range of
    a benchmark's counted seeds ÷ their mean).
- **Done when:** all 312 runs have a row with a status other than `error`, and VPR's block counts for each file equal
  `fpga_table.csv`.
- **Status:** done 2026-11-06 00:41. All 312 runs end `ok` (23 h 15 min, 5 at once), and VPR's block counts equal
  `fpga_table.csv` on all 26 files. The numbers below are from these runs (seeds 11, 13, 17; channel width 300).
  - **No failure.** Every benchmark fits and routes on every file, so no $F$ is 0.
  - **$F$ by level.** $F$ lies between 0.959 and 1.011. Its mean over the five tiles is 0.998, 0.994, 0.994, 0.971
    and 0.972 at 5, 10, 15, 20 and 25 %.
  - **The trend.** Fmax falls $1.4 \pm 0.2$ % per 10 points of area in LU32PEEng, mcml and LU64PEEng taken together
    (a line through the single runs). stereovision2 shows no trend ($-1.3 \pm 1.1$ %).
  - **Seed noise.** Fmax varies between seeds by 2 % (standard deviation) for LU32PEEng, mcml and LU64PEEng, and by
    7 % for stereovision2. With 3 seeds, one file's $F$ has a standard error of 1.1 % from its own seeds, and the
    difference of two files 1.6 %. stereovision2 gives 79 % of that variance.
  - **The tiles.** At one level the tiles' $F$ differ by 0.5 to 3.3 %, about the size of the noise, so one level does
    not rank them. Averaged over the levels, 256×64 scores 0.997 and the two 512-row tiles 0.979. That gap is at the
    edge of the noise: a test of the tile effect on the four different grids gives $p$ = 0.03 against the residual and
    0.08 against the seed noise. The four 2-wide tiles remove the same columns at each level, and the benchmarks use
    no DPE tile.
  - **Run files.** 172 GB under `work/stage2/flex/`.

### Step 4: count the DL copies

- **Runs:** none.
- **Work:** Apply the metrics to the 25 files and the 3 shapes.
- **Deliverables:**
  - `dse/stage2/count_copies.py`: the counter.
  - `dse/results/stage2/dl_counts.csv`: 75 rows with copies, the resource that runs out, CLB use and time per inference.
  - `dse/results/stage2/dl_points.csv`: 25 rows with $T$.
- **Done when:** `dl_points.csv` equals the table under "Projected results".

### Step 5: check the copies

- **Runs:** VTR, your go: 4 builds × 3 seeds = 12 runs, hours per seed (estimate).
- **Work:** Write the copy wrapper, doc first. It holds $k$ unchanged heads, shares the pins among them, and feeds them
  through a register chain, so each copy sees different data and synthesis cannot merge them. Build the two tiles with
  the lowest $T$, each at its fastest level, with the largest head (ViT-B/16) and the smallest (JetClass). On the current
  counts these are 128×64 and 256×64 at 10 %.
- **Deliverables:**
  - `dse/stage2/copy_wrapper.md`: the wrapper's doc.
  - `dse/stage2/gen_copies.py`: writes the wrapper for a shape, a tile and a copy count.
  - `dse/results/stage2/copy_check.csv`: per build and seed: copies, whether the seed counts, crossbars, CLBs, memory
    blocks, and Fmax beside stage 1's Fmax.
- **Done when:** every build routes with crossbars equal to $k \times b_s$. If a build does not fit or route, drop one
  copy and rebuild; the largest count that routes is the measured ceiling. Then add the wrapper's measured CLBs per copy
  to $c_s$ and rerun step 4.

### Step 6: read the fronts

- **Runs:** none.
- **Work:** Compute the fronts from `flexscore.csv` and `dl_points.csv`. List step 5's measured copies and Fmax beside
  the counted values of those points.
- **Deliverables:**
  - `dse/stage2/fronts.py`: computes the fronts and draws the plots.
  - `dse/results/stage2/fronts.csv`: 25 rows with $1 - F$, $T$, whether the point is on its tile's front, and whether it
    is on the overall front.
  - `dse/results/stage2/fronts_per_tile.png` and `dse/results/stage2/front_overall.png`: the two plots.
  - `dse/results/stage2/dse_stage2_results.html`: the results page.
  - `dse/stage2/RESULTS.md`: the answers to Q1 and Q2, each number with the run that backs it.
- **Done when:** `RESULTS.md` answers Q1 and Q2.

## Projected results

Counted from stage 1's VPR results with stage-1 Fmax. No stage-2 run backs them. $F$ has no projection.

$T$ in µs, with each tile's fastest level in bold. Copies are ViT-B/16 / BERT-Tiny / JetClass at that level.

| Tile | 5 % | 10 % | 15 % | 20 % | 25 % | Copies at the fastest level |
|---|---|---|---|---|---|---|
| 512×64 | 32.0 | 15.4 | **10.4** | 10.7 | 11.0 | 3 / 3 / 13 |
| 256×64 | 16.4 | **8.8** | 8.8 | 10.9 | 11.2 | 4 / 4 / 13 |
| 256×128 | 24.6 | **13.8** | 13.8 | 13.8 | 18.3 | 2 / 2 / 7 |
| 512×128 | 26.8 | **14.0** | 14.0 | 14.7 | 23.4 | 2 / 2 / 7 |
| 128×64 | 10.7 | **8.6** | 8.8 | 11.0 | 11.3 | 4 / 4 / 14 |

- **Q1.** If $F$ falls as the level rises, each tile's front runs from 5 % to its fastest level. Later levels are both
  slower and less flexible.
- **Q2.** The four 2-wide tiles take the same columns, so their $F$ should be close and $T$ will separate them. 128×64 is
  fastest at 5 % and at 10 %, with 256×64 2 % behind at 10 %. 256×128 takes slightly fewer columns at 5 %, so it may stay
  on the front as the most flexible point.
- **The cap.** The CLBs cap the copies. Even with no CLB removed, 86,625 CLBs hold 4 copies of a $d = 64$ head on a
  $C = 64$ tile and 2 on a $C = 128$ tile.

## Risks

- **Benchmark sizes.** Closed by step 2: every benchmark fits every file, and its CLBs are within 21 % of the estimate.
- **A small load.** Confirmed by step 3. Alone, each benchmark fills 1.5–12.9 % of the original's CLBs (step 2), and
  its Fmax loss at 25 % is about 3 %, close to the seed-to-seed noise. This is why the plan is on hold.
- **Stage-1 Fmax.** $T$ uses Fmax measured on one head on a smaller grid. Copies spread over the whole chip may run
  slower. Step 5 measures this at two points only.
- **Full chips.** A count that uses 98–100 % of the CLBs may lose a copy to the wrapper's logic, for example 14 JetClass
  copies on 128×64 at 10 %.

## Out of scope

FC layers, DIMM alone, and any change to the head RTL.
