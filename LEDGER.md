# Ledger

The one ledger of the project: status, decisions, open items. Run files and logs go in `work/` (gitignored). The log of
the work up to 2026-11-03, and the "Needs you" items it closed, are on `main` (`main:v3/LEDGER.md`); this file starts
with the branch `nifa++`.

## Status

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
| 2026-10-28 | **simulator-v2's goal is generality, not RTL exactness.** It must extend to larger workloads and other operator types and be easy to use; a 10–15 % cycle difference against the RTL is acceptable. Analytical calculation and transaction- or event-based simulation are both acceptable. The legacy simulator keeps its own rules (2026-10-14). | user ("the simulator should be as extensible as possible, and easy to use") |
| 2026-10-30 | **Azure-Lily's crossbar port is priced per bit like NL-DPE's** (16-bit words at 0.0012375 pJ/bit, 2.5× below the legacy per-word price): expected and intended. | user |
| 2026-11-02 | **The result tables name their design, old or new, in the folder and in the file name.** `dse/results/new/` the live tables, the only ones the pipeline reads and writes; `dse/results/old/` the 40-bit port's, verbatim copies of git `5287081` / `958ce53` that nothing writes (`data.py --check-old`). `dse/data.py tablePath(table, design)` is the one place that knows the layout; derived outputs stay in `results/`. | user |
| 2026-11-02 | **The workload page's final results rank by $\sqrt{ADP^{FC}\, ADP^{ATT}}$, unnormalized;** an attention head's latency is shown as three phases, fill + query tiles × cycles per query tile + drain (`experiment.md` §4.4), with no per-stage share of $T$ (the stages overlap). | user |
| 2026-11-03 | **The branch `nifa++`:** three folders `rtl/` `sim/` `dse/`; the simulator in `sim/` is the default and the legacy one stays as `sim/legacy/`; the specs stay; `CLAUDE.md` and `memory.md` short and current; every DSE result stays. | user |
| 2026-11-03 | **The ATLAS stage runs on `nifa++`:** `atlas/` is a submodule at the root (branch `nl-dpe`), the scope `docs/atlas_support.md`; the author's folder checks out `nifa++`; `main` gets no new work. | user |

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
   `dse/results/*/dse_results*.html` when convenient.
6. **ATLAS support for NL-DPE (2026-11-03): the decisions before a design doc** (`docs/atlas_support.md` §5; the
   flow, the seam and the gaps are its §1–§4).
   - (a) **D1, the numerics (blocking).** atlas accepts a target only bit-exact against the HGQ2 golden: int32
     accumulate, then a right shift by in_frac + w_frac − out_frac with RND / TRN and WRAP into 8 bits (the
     attention benchmark's $Q$: a shift of 12). The `dpe` drains `trunc8` of the exact sum, no shift; the DIMM's
     product uses the integer EXP / LOG forms. Options: A) a requant shift in the crossbar's output stage (a change
     to the certified `dpe`, both twins, the model, the oracle); B) a wider drain and the shift in soft logic (a
     port change); C) the target's own behavioral model as its golden, the HGQ2 comparison off for `nl_dpe`
     (area, latency, energy; no accuracy claim); D) shift-0 HGQ2 models. Recommended: A for the weight-stationary
     target, C for the DIMM (the only option there short of a redesign).
   - (b) **D2, the fabric:** our auto layout (resource-sum area) or atlas's fixed 231 × 282 device at the common
     core area (about 2.1 G MWTA; "fits" is a result); which configs first (128×64; 512×256 and 512×128; all 9).
   - (c) **D3, the order:** phase 1 the weight-stationary `nl_dpe` target (fc, mlp, conv via im2col, the
     projections) + the fabric + the runner hooks, gated by gemm-ip-gen's Icarus tests against our oracle and a VTR
     run here (crossbars == $VH$ per layer); phase 2 the DIMM two-operand target (attention and transformer end
     to end, the softmax in hls4ml's soft logic); phase 3 `sim/`'s kernels fed from the manifest beside VTR.
     Docs first, on `atlas/`'s `nl-dpe` branch.
   - (d) **D4, git:** push atlas's branch (`! git -C atlas push -u origin nl-dpe`; write access to
     `itsruthwik/atlas`, else a fork and a new `url`); `make setup` for `atlas/.venv` (Keras-3 / TensorFlow).
