# v3 ledger

The single ledger of v3 (PLAN R5): status, decisions, needs-you, log. Run files and logs go in `v3/work/`
(gitignored).

## Status

- **2026-11-03, the DSE stage closes: the work since `b0ba4ca` is checked and committed** (you: "we are moving to
  next stage", then "commit and push please"). Committed `38d7aa7` (the DSE work, 70 files) and `e971c1c` (your
  simulator-v2 work and the draft `docs/simulator_v2.md`, 9 files). Open: your push, `! git push origin main`
  (the agent's `git push` is denied), and the EDAP republish (Needs you 30 (e)). Your `cleanup_bitplane.sh --go`
  is done (16 retired files; 30 (f)).
  - **Since the last commit:**
    - 2026-10-27 (late): the resource tables;
    - 2026-10-28: the crossbar tile step by step and the cross-family score $g$ (ADP page version 30);
    - 2026-11-02: `fc_breakdown.py`; the results layout (`results/new/`, `results/old/`, derived outputs in
      `results/`; your cleanup run git-removed the four old-path tables);
    - 2026-11-02: the page "DSE workload analysis" (`workload_page.py`, `attn_phases.py`; version 4, public,
      https://claude.ai/artifact/Q44RjAhPfJCBfpFKCSmQ4y).
  - **Gates on today's tree, all exit 0** (logs `work/tmp/gates_2026-11-03/`):
    - tools: copies 26/26, check_twins, lint_rtl, check_head_params, `f2_check`; `checkEquivalence` ALL EQUAL;
    - self-tests: `data` (and `--check-old` 5/5), `attn_phases` (28, plus `--check` on both designs), `workload_page`
      (96), `fc_breakdown` (68), `results_page`, `breakdown` (66), `rank` (26), `vtr_dse`;
    - `run_all.sh` rewrites every tracked result byte for byte (images aside).
  - **Pages:** ADP (version 30) and the workload page (version 4) match the local files. The EDAP page (version 5,
    2026-10-27) is behind in two text lines and no number: its data line names the removed `results/*_priced_results.csv`,
    and its lede gives 512×128's tile change in the older words.
  - **Your simulator-v2 work since 2026-10-28, committed in `e971c1c`:** `kernel.py`, `schedule.py` and
    `testSchedule.py` are new; `core.py`, `gemm.py`, `testCore.py` and the two JSONs are edited. `testSchedule`
    passes (ALL PASS); `testCore` passes 6 of 7. The failure is `testProgram`, on the int32 weights, unchanged since
    2026-10-26.
  - **GitHub `main` is `5a4d4a8`.** Local `main` is 9 commits ahead: `a4cca72` … `b0ba4ca`, then `38d7aa7`,
    `e971c1c` and the commit recording them.
- **2026-10-27 (evening), the results page's breakdowns are redrawn your way** (Decisions 2026-10-27, the
  breakdowns; `experiment.md` §5): the area, energy and latency bars are the config's $G$ over the lowest config's
  (lowest = 1), split by part; every share is the geometric mean over the family's shapes, scaled to 100 %, FC
  included; the critical path is shown at four stages (GEMM, $QK^T$, softmax, PV).
  - **What moved:** FC's shares (by the geomean instead of the summed total): tiles 44–81 % of the area (42–79 %
    before); its CLB adds are 0 by geomean at $R \ge 256$, where 1 of 4 shapes ($R = 256$) or 3 of 4 ($R = 512$) has
    $V = 1$ (12–16 % where present). Attention's shares moved by at most 0.1 point (the scaling to 100 %). No
    ranking, score or front is touched: the priced tables and `latency_area.json` are byte-identical.
  - **The stages:** $QK^T$ leads at $C = 64$ (62–65 %), the softmax at $C = 128$ (48 %), GEMM at $C = 256$ (56 %);
    PV is absent from the path of 4 of 6 heads at $C = 128$ and 2 of 6 at $C = 256$, so its geomean is 0 there (the
    page and the figure say so; 3–12 % where present).
  - Gates: `config_table --self-test` 301 checks, `results_page --self-test` ALL PASS. Logs
    `work/tmp/gates_2026-10-27_split/`.
  - Republished: ADP version 25 (https://claude.ai/artifact/KiVh2rqfLT4ifXSiCMxbeR); the EDAP page is unchanged.
    Committed `ef18af9` (21 files). Open: your push, `! git push origin main`.
  - **Later: the resource tables** (Decisions, the breakdowns row, item 4): below the FC and attention figures, each
    config's geometric mean over the workloads of VPR's CLBs, DPEs (crossbars) and BRAMs.
    `breakdown.py` gains `resources` and a self-test (66 checks: `summarize` and `geoCount` on adversarial inputs,
    the resources recomputed from the rows). ADP version 26; version 27 drops the tile-cells column (you: "I just
    need the resource count"). Not committed.
  - **Your question, is the critical path misleading?** It is exact for what it measures (the waits that set `done`),
    but not a latency breakdown: the stages overlap, so their busy time is 2.4–3.8× T in total. Measured per stage
    (busy = the union of its steps, the lanes of `stage_analysis.simulate`; `work/tmp/stage_busy_2026-10-27.log`):
    ViT-B/16 at 128×64 has QKᵀ busy 97 % of T, softmax 88 %, PV 83 %, the accumulator 89 %, while the path gives
    them 94 / 1 / 0 / 2 %. The busy view and the time diagram need `stage_analysis.py` ported to the bit-plane
    model (frozen since 2026-10-23); proposed, not started.
- **2026-10-27, the crossbar tile's logic is counted your way, and the DSE is re-priced on it** (your go: "go ahead
  with steps 1-3 and the re-price"). The logic is the cells and the ACAM, plus R input-buffer bits and 8C
  output-buffer bits at 0.1729 µm² per bit (an 8-bit entry), with no DAC (Decisions 2026-10-27).
  - **One tile changes:** 512×128, from 3 × 9 to 2 × 9 (1.977 columns). The other eight keep their shape; their block
    area falls by 0.7–5.1 %.
  - **The results** (512×128's VTR metrics are still its 3 × 9 runs'):
    - 512×128: FC $G_A$ 0.216 → 0.167 and $G_{ADP}$ 0.107 → 0.082 (still 2nd); attention $G_A$ 0.527 → 0.501 and
      $G_{ADP}$ 0.532 → 0.506 (still 6th);
    - the cross-family $d$ 0.543 → 0.513: 4th, 0.001 ahead of 128×64;
    - EDAP: attention 7th → 6th, and the FC front ($G_D$ against $G_E \cdot G_A$) is now 512×256 and 512×128.
    - **No ADP front changes, and no other row moves.**
  - **Gates:** `testArea` (new rule, 122 checks), `f2_check` ALL PASS, `gen_arch --check` 9/9 (11 planted faults
    caught), `checkEquivalence` ALL EQUAL on the new reference `ref_2026-10-27_tile`. Against `ref_2026-10-23_w1`
    the only differences are the 10 rows of 512×128 (area columns). The `results_page`, `data` and `vtr_dse`
    self-tests pass.
  - **Found and fixed on the way:** the committed `attn_vtr_results.csv` began "cshape" for "shape", so
    `run_all.sh` stopped at `attn_rows.py`. A stray character came in on 2026-10-26 at 14:47:57, after the 14:40
    pricing, and was committed in `a4cca72`. The 54 rows equal the published priced rows' inputs, so the published
    results were unaffected. Header restored.
  - **Then (your decision):** no VTR re-run for 512×128 ("I dont think the VTR results of 512x128 will change much").
    The pipeline was re-run, with the same results and only the page note changed. Both pages are republished: ADP
    version 24 (https://claude.ai/artifact/KiVh2rqfLT4ifXSiCMxbeR), EDAP version 5
    (https://claude.ai/artifact/Bav6WbouBVykbYQ2sMhN12).
  - Committed `23e47e2` (49 files). Your push: `! git push origin main` (origin/main = `5a4d4a8`; main is 3 commits
    ahead, 4 with this record).
- **2026-10-26 14:50, FC-2048x256@512×64 has its three seeds: 11, 31 and 47, Fmax 272.4 MHz** (was seed 11 alone,
  290.9). The 15 primes 29–89 ran in parallel (14:20–14:37): 5 routed (29, 31, 41, 47, 67), 10 unroutable at
  W = 300; with seeds 11–23, 6 of 20 route. Your pick, set before the results: seed 11 + the first two routed seeds
  to finish (31 after 63 s, 47 after 79 s); 29, 41 and 67 are noted "routed, not counted" (`vtr_dse.SEED_PICK`).
  The mean of all six routed seeds would be 274.7 MHz. No rank or front moves: 512×64's FC $G_D$ +1.7 %, its FC ADP
  0.135 → 0.138 (still 4th), its cross-family distance 0.3827 → 0.3835 (still 1st, 1.6 % ahead of 256×64), FC
  EDAP 0.031 → 0.032 (still 3rd). Both pages republished (ADP version 22, EDAP version 4). 15:40: written up in
  `experiment.md` §8–9 and committed, `a4cca72` (44 files); your push: `! git push origin main`.
- **2026-10-26 12:15, the two extra seeds of FC-2048x256@512×64 are unroutable too** (your decision: "route two other
  seeds for this build only"). Seeds 19 and 23 ended "unroutable with a channel width factor of 300" (25 and 13
  overused nodes, 5 min each), as 13 and 17 had: the build routes on 1 of 5 seeds. Its row keeps seed 11 alone
  (290.9 MHz, `ok` 1, the note naming the four unroutable seeds); the results do not move (`run_all.sh`: the priced
  tables, rankings and every figure but `edap/dse_fc.png` byte-identical). Both pages now say which build has fewer
  than three seeds instead of "the mean of the three seeds" everywhere, republished (ADP version 21, EDAP version 3).
  `dse_resume.py` had logged the two failures as "VPR exit 2" and never put them in the failures log: fixed, with a
  self-test case. Open for you: 27 (f) (keep the one-seed Fmax, or another way), the write-up of `experiment.md` §8–9,
  the commit (27 (h)).
- **2026-10-26 08:20, THE DSE RESULTS OF THE BIT-PLANE RTL ARE PRICED AND EVALUATED** (your order: everything in first;
  the last seed, BERT-base@256×256 s13, was redone at 08:11, 72.0 MHz). `run_all.sh` on the complete tables: 36 FC and
  54 attention rows priced, `check_energy` ALL PASS, rankings, breakdown, config tables (self-test 241 checks), figures,
  both pages (`dse/results/adp/dse_results.html`, `edap/`). FC (36 builds): the front is 512×256 alone ($G_A$ 0.16, $G_D$ 0.47, $G_E$ 0.20); by ADP then 512×128 (0.107), 256×256
  (0.123), 512×64 (0.135), 256×128 (0.140), 256×64 (0.191), 128×128 (0.345), 128×64 (0.392), 64×64 (1.0). Every FC build
  is one pass of 19–24 cycles; Fmax runs from 226 MHz (64×64, 60 crossbars) to 414 MHz (512×256, 2), near the crossbar
  block's 450.6 MHz ceiling for the small tilings. Attention (54 builds): the front is 128×64 → 256×64 → 512×64 →
  256×128 → 512×256; by $G_{ADP}$ 128×64 (0.332), 256×64 (0.339), 512×64 (0.358), 64×64 (0.364), then the C = 128
  configs (0.48–0.54) and the C = 256 configs (0.92–1.0) (corrected 2026-10-26 15:30: the figures first written
  here, 0.249 ... 0.75, were $G_A \cdot G_D$, not $G_{ADP}$; the order is the same). The head's cycles fall with I (6.3k at C = 64, 4.3k at 128, 3.3k at
  256) while its area rises with it (14.6k, 26–28.5k, 51–55k CLB) and Fmax falls (103–113, 96–101, 78–82 MHz). Across
  the families (ADP) the front is 512×64 → 256×64 → 128×64 → 512×128 → 512×256; closest to the origin 512×64 (d 0.383)
  and 256×64 (0.390), then 256×128 (0.504) and 128×64 (0.514). Energy: attention $G_E$ 0.76 at 128×64 up to 1.0 at
  256×256; FC 0.19 at 512×128. VPR packs fewer memory blocks than the model on 53 of 54 attention builds (−16 to 0 %).
  Critical path (attention): DPE compute 44–66 % of the cycles; by module the QK farm leads at C = 64 (55–56 %), the
  accumulator at C = 128 (47 %), the projections at C = 256 (50 %); the projections end at 40 % of the cycles (median).
  Against the previous head (the 2026-10-16 run re-priced on 2026-10-22: FC front 512×256 → … → 128×64, attention
  front 128×64 alone, cross front 128×64 and 256×128): FC collapses to one dominant config, attention's front widens to
  five because the bit-plane head gets faster with I, and the cross front moves to 512×64 / 256×64. Open for you: the
  FC build with one routed seed (27 (f)), the memory-block tolerance (27 (a')), the write-up of `experiment.md` §8–9
  and CLAUDE.md's result lines (updated with these numbers), the pages' publishing, the commit (27 (h)).
- **2026-10-26 01:55, the DSE VTR sweep is over: 52 h 28 min, 90 builds, exit 1 for the recorded failures (two unroutable
  FC seeds, three killed seeds).** 88 syntheses in the run plus the two fixed JetFormer-150P builds (merged into the
  table at 02:00: 85.5 and 90.7 MHz, every step skipped); 266 VPR seeds in the run plus 6 of the fix run and 2 redone.
  The attention table has 53 of 54 builds with three seeds; BERT-base@256×256's killed seed 13 is being redone by the
  queued `dse_resume.py` (VPR since 01:55, about 4 h). The FC table has 35 of 36 with three seeds, FC-2048x256@512×64 with
  one (27 (f)). Then, and only then (your order of 2026-10-25): `dse_resume.py --scan`, `bash v3/dse/run_all.sh`, the
  write-up (log entries of 18:30 and the one to come).
- **2026-10-25 18:30, the results pipeline is ready for the sweep's tables (you: after the VTR results "we just need to
  invoke the simulator ... then plot").** `run_all.sh` ran end to end on a scratch copy of today's tables
  (`DSE_RESULTS=v3/work/tmp/stage5/results`, three 256×256 heads filled with placeholders): priced rows, the energy check
  (ALL PASS on the regenerated rows), rankings, breakdown, config tables (self-test 241 checks), figures, both pages. The
  page's asserted claims about the 2026-10-16 data and its pre-bit-plane prose are now computed from the data; the
  breakdown's closed forms left; the config table's FC closed form follows the bit-plane pass. When the driver exits:
  the merge of the two fixed rows, `dse_resume.py --scan`, `bash v3/dse/run_all.sh` (a minute), then the write-up
  (`experiment.md` §8–9, the page's narrative) and the commit (log entry of 18:30).
- **2026-10-23 23:10, the sweep's two Parmys failures (JetFormer-150P at 256×256 and 512×256) are fixed in the RTL and
  re-run (your go: "fix it and rerun the JetFormer two failing case only").** Cause: the accumulator's `so_mem` at
  $W = \lceil P_{oc}/N_{OC} \rceil = 1$ is a one-word array, a depth-1 memory to synthesis, which Parmys does not map;
  these are the only two of the 90 builds with one. Fix: the so plane is a register at $W = 1$ (`g_so1`), the memory
  stays for $W \ge 2$ (`ip/softmax/acc_spec.md` §10 item 11; both twins, the model, a new GATE-2 case `acc_w1`).
  Gates: twins, lint, head params, F2 10/10 (+ `testSoAtW1`), the driver self-test, equivalence re-frozen as
  `ref_2026-10-23_w1`, GATE 2 of the accumulator 20/20 (corpus `work/corpus/w1/acc_64x64`), and a structural proof
  that a $W \ge 2$ build's Parmys netlist is unchanged, so the other 52 attention results stand (log below). The
  re-run finished 2026-10-24 12:39 (0 errors): JetFormer-150P@256×256 85.5 MHz, 35,054 CLB, memory 344/387;
  @512×256 90.7 MHz, 32,266 CLB, 342/387; both wc 114/114 (log `work/dse/vtr_dse_fix.log`). Their rows wait in
  `work/tmp/fix/attn.csv` for the one merge command of Needs you 27 (e) after the sweep's driver exits.
- **2026-10-23 21:26, stage 4 runs: the DSE VTR sweep of the 90 builds (54 attention + 36 FC), seeds 11, 13, 17, 48
  workers (your launch).** Your `python3 v3/dse/vtr_dse.py --seeds 11,13,17 --jobs 48` of 21:23 ran in the terminal's
  foreground and ended with the interrupt (its 48 elaboration processes with it); the same command was relaunched at
  21:26 in its own session: driver pid 3407780 (`work/dse/vtr_dse.pid`), every event `work/dse/vtr_dse.log`, stdout
  `work/dse/vtr_dse_full.out`; watcher `dse/dse_watch.py` pid 4029079 since 2026-10-24 14:45 (pid 3408988 before;
  `work/dse/dse_watch.pid`), a report every 90 min appended to `work/dse/vtr_dse_status.log`. The tables `dse/results/attn_vtr_results.csv` and
  `fc_vtr_results.csv` fill in place as builds finish; the folders are `work/vtr/dse/<build>_<hash12>/`. To stop: kill
  the driver by its pid, then its tools (their pids are in the run log); to resume: the same command (finished steps
  are skipped). Estimate: 1–2 days wall, set by the twelve $I = 256$ builds. The elaboration verdict of the 90 builds
  is in the log entry of 21:26.
- **2026-10-23, the DIMM revision (your go) is done and smoked at 128×64; stage 4 waits for your review (Needs you 27).**
  The feed follows rule C (the add in the crossbar's rows where $R \ge 2C$; the adders stay on square arrays), the QK
  farm is $N_E = d$, the B register, the drain input and the root are simplified (`ip/dimm/spec.md` §10 item 11).
  Functional checks: DIMM 16/16 at 64×64 and 16/16 at 128×64, head 5/5 + 6/6; F2 10/10; the reference is
  `work/equivalence/ref_2026-10-23_qkd` (ALL EQUAL). Smokes at 128×64, seed 11 (log below): QK DIMM 66 crossbars,
  111.9 MHz, 6,830 CLB, 75 memory blocks (17 min); PV DIMM 129, 172.6 MHz, 8,913 CLB, 224 (18 min); the head 218,
  **116.0 MHz, 17,998 CLB, 429 memory blocks, 2 h 5 min** (the previous head (2026-10-16 run) at 128×64: 282 crossbars, 132.1 MHz,
  12,887 CLB, 400 blocks). The crossbar tile's data pins are no longer swappable (VPR's post-route pin fix-up aborts
  on them). The projection page (3b) and `dse/results/projection/` are stale ($N_E = 2d$, the adders in logic).
- **2026-10-23, the soft-logic trims (options 1–4, your go) are done through GATE 2; the trimmed 256×128 smoke runs**
  (log below). GATE 2 passes on every corpus (DIMM 16, softmax 18 + 1 + 5, accumulator 19 + 5, head 5 + 6); the 80
  builds elaborate with the simulator's crossbars and memories; the reference is `work/equivalence/ref_2026-10-23_trim`.
  The flow's own count of the head at BERT-Tiny 256×128 goes 367k → 236k flip-flops (1.63M → 1.39M cells). The cycles
  over the 48 builds move −2.4 % to +5.5 %. Stage 4 still waits for your go.
- **2026-10-23, stages 2, 3 and 3b of the plan done; the 256×128 smoke runs; stage 4 (the DSE VTR run) waits for your
  go (Needs you 27).**
  - Stage 2: the crossbar tile's R data pins are swappable (`equivalent="full"`); the flow takes the 32 FC builds and
    writes `dse/results/{attn,fc}_vtr_bitplane.csv`. All 80 builds elaborate with the simulator's crossbars and
    memory lists. The smoke (BERT-Tiny at 256×128, seed 11) started 02:47.
  - Stage 3, GATE 2 at 64×64, every case passes: GEMM 18/18, DIMM 16/16, softmax 18/18 + 1/1 + 5/5, accumulator
    19/19 + 5/5, head 5/5 + 6/6. One RTL bug fixed (the accumulator with $SO > LN$) and one testbench constant. The
    models are `rtl-pinned`; the equivalence reference is `work/equivalence/ref_2026-10-23` (ALL EQUAL).
  - Stage 3b: the DSE projected onto the bit-plane design (Fmax and CLB held, crossbars and memory blocks from the
    simulator; estimates), `dse/results/projection/`, and the comparison page (artifact SyaqHcS817G89Uy7FR5j1N).
- **2026-10-23, the bit-plane RTL (stage 1 of the plan) done on static gates; restore point `8acf73c`.**
  - Every module's two twins implement its bit-plane spec: the crossbar (`dpe_nldpe.v`, `dpe_blackbox.v`), the GEMM,
    the DIMM, the online softmax, the accumulator and the head. `BUF` and the crossbar's legacy parameters are gone.
  - Gates: `check_twins` (with the new width gate at 256×128), `lint_rtl` 0, `check_head_params` 48/48,
    `gen_arch --check`, `copies`, F2 10/10, `checkEquivalence` ALL EQUAL; all 75 testbench builds of the corpora
    compile (no simulation run).
  - Next (automatic): stage 2, the arch input-pin split, the flow changes, the elaboration of the 80 builds and the
    256×128 smoke; then stage 3, GATE 2 at 64×64.
- **2026-10-22, the bit-plane pass, phases 1 and 2 done (docs and the simulator; Needs you 26 = checkpoint C2).**
  - Every module's model follows the bit-plane pass. It has its crossbar charter `ip/xbar/spec.md`, its module spec
    (`ip/gemm/spec.md` new; the DIMM, softmax, accumulator and head specs) and `architecture.md` §1–§5. Every model
    is `model-only` until the RTL pass.
  - F2 10/10. The equivalence reference is re-frozen as `work/equivalence/ref_2026-10-22` (ALL EQUAL). The by-design
    diff against `ref_2026-10-18` has 0 unexpected differences.
  - The 64×64 corpora are regenerated with GATE 1 (`work/corpus/bitplane/`).
  - The DSE results are **not** regenerated: §8 still carries the pre-bit-plane cycles.
  - The RTL, the VTR smoke at 256×128 and GATE 2 follow, each on your go.
- **2026-10-22:** the row-parallel crossbar tile, area side first (decisions below; `experiment.md` §2.1, §5.1, §8).
  - The DSE now has 8 configs, and its results are regenerated as an area-only update: the cycles still use the pre-bit-plane
    ports.
  - Next, each on your go (Needs you 25): the RTL pass (GATE 2 at 64×64, the VTR smoke at 256×128), then the timing
    pass.
- **Phase:** F1, F2 and F3 are done (F3 ran one module at a time).
  - Module 1, the tiled DIMM (`dimm_tile_top`), is **closed** (2026-10-14): spec, model, both RTL twins, GATE 2 at
    64×64 (16/16, plus 5/5 bring-up), VTR smoke at 128×128.
  - Module 2, the online softmax (`softmax_online_top`), is **validated** (2026-10-14): spec, model, both RTL twins,
    GATE 2 at 64×64 (18/18, plus 5/5 bring-up), VTR smoke at 128×128. Open: one $R \ne C$ case (Needs you 3).
  - Module 3, the accumulator (`softmax_online_acc`, phase C), is **validated** (2026-10-14): spec, model, both RTL
    twins, GATE 2 at 64×64 (19/19, plus 5/5 bring-up), VTR smoke at 128×128 (12/12 crossbars, 156.3 MHz after the
    Fmax fix). 2026-10-15: its own $O_8$ memory (the O read-out leaves the cycles; Needs you 17).
  - F3 is complete: the DIMM, the online softmax and its accumulator.
  - **F4, the head** (`att_ctrl` + `att_head`, renamed from `att_layer` 2026-10-15) is **closed** (2026-10-15):
    spec `top/spec.md`, the engine's netlist features, the controller model and the head workload (ALL PASS), both
    RTL twins, bring-up 5/5 and gate H 6/6 at 64×64 (every event, the cycles and the values equal the model's), the
    softmax R ≠ C case 1/1, VTR smoke at 128×128 (278/278 crossbars, 116.5 MHz); `att_ctrl` rtl-pinned. PV B credit
    4 rows per copy with the X order rule. No further functional RTL simulation (you).
  - F5 is done (2026-10-16): VTR of the 72 builds, pricing, the latency vs area fronts per family and the
    area-delay product cross score (`experiment.md` §8), and the analysis of why attention and FC differ (§9).
  - **Now:** the simulator refactor (2026-10-17, `v3/simulator/`), the folder reorganization and the removal of v2/
    (the same day, `afb1caf`) are done and committed. Every gate is green on the tree without v2/ (log; `README.md`
    has the map and the commands). `main` is pushed (Needs you 23). Next: the sensitivity-study steps (Needs
    you 19: S-b, S-c).
  - `experiment.md`, `architecture.md` and `PLAN.md` still **wait for your review** (`simulator.md` is done).
  - Git: work on `main` (pushed 2026-10-17 as `df0c4e3`, one v3-only commit on `86dc189`). The step-by-step history
    is the local branch `att-kernel` (not pushed: it carries 1.7 GB of generated test corpora); the restore point
    `816807b` and the tag `v2-final` = `db76d1b` (v2 as it was on disk) are on it, local only.
- **Docs:**
  - `PLAN.md`: rules R1–R8, layout, reuse from v2 (with the F1 as-built notes), phases F0–F6, decisions;
  - `docs/experiment.md`: question, design space, workloads, mapping space, metrics, procedure, shape sources;
  - `docs/architecture.md`: one attention head from general modules (computation stages, ports and credits, module
    micro-architecture, gates, phases A–E);
  - `docs/simulator.md`: one behavior model per module (engine, workloads, gates, phases S0–S6; S0–S1 as built);
  - `docs/mapping_tiling.md`: parameter measurements on an earlier layer model, reference only.
- **Gates:** `python3 v3/tools/copies.py` (copy lock), `python3 v3/tools/check_twins.py` (RTL twins),
  `python3 v3/tools/lint_rtl.py` (no runtime products), `python3 v3/tools/f1_check.py` (F1),
  `python3 v3/tools/f2_check.py` (F2 = the ten simulator tests `v3/simulator/tests/test*.py`);
  `python3 v3/simulator/tests/checkEquivalence.py` (the refactored simulator against the frozen
  pre-refactor outputs); per module `ip/<module>/tb/run_*_rtl.py` (GATE 2 through `tools/rtl_gate2.py`: values,
  every event, total cycles); runs and logs in `v3/work/`.
- **R8 (weight preload) in the copied testbenches:** `tb_softmax_online_top.v` already preloads, and the DIMM's
  rewritten `tb_dimm_tile_top.v` preloads (F3). The other three still strobe and change when their module is next
  worked on; each edit takes the file out of `tools/copies.py`'s table (its v2 sha256 stays in `tools/copies.lock`):
  - `ip/softmax/tb/tb_att_ocarry_top.v`: phase C (`g_x[*].u_lg` LOG, `g_x[*].u_ex` EXP);
  - `ip/xbar/tb/tb_dpe_nldpe.v` (`dut`, mode from `+MODE`) and `ip/gemm/tb/tb_gemm_top.v`
    (`gen_v[*].gen_h[*].u_dpe`, REGULAR): before their next RTL run.
- **Next:** F5 on your go: the model's cycles and energy for the 72 builds, VTR on them (Needs you 16), pricing and
  rankings; before it, the head Fmax work (15) and the O read-out checks (17). Any full iverilog launch waits for your
  approval.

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
| 2026-10-14 | Testbenches preload the crossbar weights at zero simulated time (`$readmemh`, then a hierarchical write of each `dpe`'s `weights` and `mode_q` after every reset); no cycle-by-cycle weight strobes, in any case (`PLAN.md` R8). | user |
| 2026-10-14 | Simulator code is written in a general way and kept as simple as possible, without over-engineering: module models are wirings of shared stages (`sim/stages.py`). You review it and take control of its future development. | user |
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
| 2026-10-15 | **No O read-out in the cycles, in the simulator and in the RTL:** the read-out is set by the 40-bit port, not by the crossbar size or the mapping. Implementation (you, the same day, after the first version's extra memory): **no O reader**; the head outputs the final $O_8$ values, `o_v` (1 bit) + `o_d` ($N_{OC}$ × 40 bits), as the normalize jobs drain them, and the O projection reads them (`acc_spec.md` §10 item 7). `run_done` pulses at the run's end, so the head's `done` = the last run's $t_{o8} + 2$, and $T = t_{done} - t_{start}$ (`experiment.md` §5). | user |
| 2026-10-17 | **v2/ is untracked and removed from the tree** ("now we are fully committed to v3"). Its last state is the tag `v2-final`; the copy lock (`tools/copies.py`) reads its sources from the tag; the F1 gate no longer runs v2. | user |
| 2026-10-17 | **`CLAUDE.md` is rewritten for v3** (112 lines; the v2-era text is commit `d44e71d`). | user |
| 2026-10-17 | **One ranking notation for both views:** per workload, score = value ÷ the worst config's value (1 = the worst, lower is better); $G_X$ = their geometric mean over a family's workloads, $X$ = A, D, E, ADP, EDAP. The EDAP view changes from best ÷ EDAP (higher is better) to this; its ranks and every Pareto front stay; its cross-family distance is now from the origin of $(G_{EDAP}^{FC}, G_{EDAP}^{ATT})$ (`experiment.md` §5). | user |
| 2026-10-17 | **The pass price: the whole array fires every time, only the rows in use are read, outputs full.** The $R \times C$ cells, the ACAM on every column, the output buffer and the output drain are charged in full; the input-buffer bytes and the input port words follow `ROWS_USED` (P29). The earlier full-array price on both sides overcharged every conversion pass on $R > C$ arrays and every GEMM pass with $K < R$ (`simulator/platform/prices.py`). | user |
| 2026-10-17 | **Area and energy splits per config** (the (b) and (c) panels): attention = the geometric mean of each share over its 6 shapes; FC = the share of the total summed over its 4 shapes (FC builds without a memory block or a CLB add would make a geometric mean 0). Energy parts: DPE passes, CLB adds + compares, the passes' block-RAM port traffic, memory bytes. **Superseded 2026-10-27:** the geometric mean for both families, the bars normalized to the lowest config. | user (recommendation accepted) |
| 2026-10-18 | **`dse/results/` holds both families, one VTR table and one priced table each:** `fc_vtr_results.csv` (the 48 FC rows of v2's VTR table, verbatim), `fc_priced_results.csv` (the v3 model on them, `dse/fc_rows.py`), `attn_vtr_results.csv` (`dse/vtr_dse.py`), `attn_priced_results.csv` (`dse/attn_rows.py`). `fc_snapshot/` is merged away; v2's own rows and ranking are the regression reference in `simulator/tests/ref/`. `rank.py` and `breakdown.py` read the two priced tables and never run the simulator. The FC shapes are `space.py FC_SHAPES`. | user |
| 2026-10-18 | **The simulator drains all C columns on every pass (your own edit of `core/crossbar.py`: `OUTPUT_CYC` from C, `colsUsed` removed), the RTL keeps the early-stopping P29 drain.** Energy and timing now both charge the full output side. The model is therefore not RTL-pinned for passes with COLS_USED < C (3–8 % of the attention passes at C = 128 and the larger C = 256 arrays, all of them at 128×256). Earlier the same day you had kept the P29 drain; this supersedes it. | user |
| 2026-10-22 | **The row-parallel crossbar tile, area side first.** Each crossbar gets $R$ data pins in and $C$ out, plus the 7 control inputs and 5 status outputs. Tile: $H = \lceil \max(R+7, C+5)/60 \rceil$ and $W = \lceil (A_{logic} + A_{xbar}) / (2239\,H) \rceil$; every cell is charged 2239 µm², routing included. $A_{logic}$ is `nl_dpe/area_power.py` (buffers of $\max(R, C)$ entries, the DACs). $A_{xbar}$ is COFFE's row-parallel local input crossbar (`coffe_flow_22nm/sweep_summary_full.csv` `total_um2`). XML: pins `spread`, the CLB's Fc (clock 0), switch blocks everywhere. Held: the mapping counts, and channel width 300 (COFFE's W = 320 is noted). This pass prices the area only; the timing, the streams and the RTL follow, each on your go (`experiment.md` §5.1). | user |
| 2026-10-22 | **8 DSE configs:** $R \in \{128, 256, 512\}$, $C \in \{64, 128, 256\}$, $C \le R$; the 1024-row arrays and 128×256 leave. 64×64 is the functional-validation size only (GATE 2); 256×128 is the VTR smoke point (`experiment.md` §2.1). | user |
| 2026-10-22 | **The row-parallel pass** (for the timing pass; not built yet): 1 cycle loads a bit plane, 1 fires it, and 8 drain. The ACAM fires at cycle 9 and the drain starts at cycle 10, when the next load may start. There is no second accumulator or output register. Back to back, a pass starts every 10 cycles; alone it takes 18 (`architecture.md` §1, platform row). | user |
| 2026-10-22 | **Bit planes on the wire:** a window is 8 plane words, LSB first; an element wider than 8 bits uses $\lceil E/8 \rceil$ lanes; 10 cycles per pass back to back, 18 alone; soft corner-turns where whole values are needed (`architecture.md` §3.1, `ip/xbar/spec.md`). | user |
| 2026-10-22 | **Every stream around the crossbars widens to $I$ bits per cycle as planes**, including the softmax score reader and the head's X and O. The mapping counts and the credit sizes are held ($N_{OC}$ by the 40-bit floor rule, `PB_CAP` = 4, two $\log P$ slots). Energy keeps its per-byte accounting. | user |
| 2026-10-23 | **No interim re-pricing:** the DSE results come only from the full flow (bit-plane RTL, VTR of every build, then pricing). | user |
| 2026-10-23 | **Held design choices of the bit-plane RTL:** 2 $\log P$ slots (`LP_CAP`, PV `A_SLOTS`); the accumulator's LOG feed at $I/8$ lanes (`PRE_LOG` 17). | user (recommendations accepted) |
| 2026-10-23 | **The 256×128 smoke of the trimmed RTL was stopped** (1 h 16 min in ABC, no result; "stop the run ... to do a fast evaluation"), and the DIMM is revised before any further smoke. **The small sizes:** 64×64 for the functional check of the adder branch (its arch XML is a `vtr/gen_arch.py` `SMOKE` point); **128×64** for the functional check of the crossbar-add branch and for the smokes (the smallest array with $R \ge 2C$, the same $I$ as 64×64, the DSE's best attention config). | user |
| 2026-10-23 | **One arch folder, one set of result files.** `vtr/arch/` holds the 9 row-parallel XMLs (`vtr/gen_arch.py`, templated from its own 128×64 member; `--check` regenerates all 9 byte-identically); v2's 12 XMLs leave the tree and the copy lock (the user's `git rm`; `git mv arch_rowpar arch`). The DSE sweep regenerates `dse/results/attn_vtr_results.csv` and `fc_vtr_results.csv` in place (a build's line replaced as it completes; lines of builds outside the run leave the table at the first write; v2's FC rows stay the regression reference in `simulator/tests/ref/`); the `*_vtr_bitplane.csv` files and the projection pages (`dse/results/projection/`, `compare/`, `projection.py`, `compare_page.py`) go. The pricing scripts take each row's mapping from the table (N_E), so the tables stay self-consistent whichever run they hold. | user ("creating a new separate folder/paths make our experiment very inconsistent") |
| 2026-10-26 | **VPR's counts are the reference; the simulator's memory prediction is an estimate, not a gate.** The area counts VPR's CLBs, crossbar tiles and memory blocks; the model's block prediction (below VPR's count on 53 of 54 attention builds, by up to 16 %) is reported beside it and sets no flag. The ±5 % tolerance proposal of 2026-10-23 is dropped. | user ("we use VPR results as the reference. our simulator is only a estimate not the golden value") |
| 2026-10-26 | **FC-2048x256@512×64 is measured on seeds 11, 19 and 23:** seeds 13 and 17 are unroutable at channel width 300 (the only such build of the 90), so two other seeds replace them for this build alone; the method's seed set stays 11 / 13 / 17 everywhere else, and the row says so. **Outcome (11:59): seeds 19 and 23 are unroutable too; the row keeps seed 11 alone, flagged** (log 12:15; Needs you 27 (f)); superseded by the next row. | user ("route two other seeds for this build only") |
| 2026-10-26 | **FC-2048x256@512×64: Fmax = the mean of seed 11 and the first two of 15 more seeds to finish routing.** The primes 29–89 ran in parallel (VPR alone on the build's netlist, W = 300); the first two routed seeds to finish were 31 and 47, so the row counts 11, 31 and 47 (272.4 MHz). The other routed seeds (29, 41, 67) are noted "routed, not counted", the unroutable ones by name; the pages say so (`data.seedExceptions`). `vtr_dse.SEED_PICK` holds the pick. Chosen before the results (alternatives offered: the first two in prime order, every routed seed, the three highest Fmax). | user ("spawn all the primes seeds and collect the fastest 3 seeds results"; "11 + first 2 to finish") |
| 2026-10-23 | **64×64 joins the design space: 9 configs,** $R \in \{64, 128, 256, 512\}$, $C \le R$ (54 attention + 36 FC builds, 90 in the sweep). It is also the functional-validation size, so the square-array branch of the DIMM (the adders in logic) gets measured by the sweep itself. Reverses the 2026-10-22 decision that kept it validation-only. | user ("space.py does not have the 64x64 case ... you missed the key case") |
| 2026-10-23 | **The crossbar port's traffic is priced on the row-parallel interface:** the port is $R$ bits in and $C$ bits out per cycle, so a pass moves $P$ planes of the rows in use in and $P$ planes of every column out, priced per bit (`nl_dpe.json` `port`, `energy_pj_per_bit` 0.0012375 = the block-RAM access price per bit of its 40-bit port, so the term is continuous with the pre-bit-plane 40-bit words without their rounding). `port_width_bits` 40 is gone from the compute tile; `nl_dpe.json` leaves the copy lock (FORKED; sha256 of the verbatim copy 64e32f350f0b1f891448a7bb39df141ccfc015fc34f11ef58fa7801b1b12f4f4). Over the 48 builds e_total moves −0.07 % to −0.14 % (traffic −1.0 to −1.7 %; 4.7–8.4 % of the head's energy). `nOcFloor` stays held (a mapping-derived parameter: the mapping does not change). | user ("we need to fix the port_width_bits ... input bits equal to R bits per cycle and output bits equal to C bits per cycle") |
| 2026-10-23 | **The crossbar tile's data pins are not swappable after all** (`equivalent="none"` on both input ports; the morning's `full` on the R data pins is dropped). The first VPR runs on the row-parallel XMLs (the QK and PV DIMM smokes at 128×64) routed successfully and then aborted in VPR's post-route pin fix-up: `vpr/src/pack/post_routing_pb_pin_fixup.cpp:559 find_mapped_equivalent_pb_pin_by_net: Assertion '1 == cnt' failed` (signal 6, exit 134), the step that rewrites the packed netlist for pins the router swapped. The legacy XMLs had no equivalence on this tile (a single 47-pin port, no attribute) and never ran that step. The fix stays on our side (the arch XML is our input; no VPR analysis): the router swaps no pins, the tile's area keeps charging the local input crossbar (pessimistic for us, not optimistic). The port split (data / control) stays. | user ("drop the equivalent full and rerun only the VTR smokes") |
| 2026-10-23 | **The DIMM feed, rule C: the log-domain add uses spare rows where the array has them.** Where $R \ge 2C$ the EXP crossbar's weights are the identity stacked twice (rows $r$ and $I + r$ to column $r$, $2I$ rows in use) and the row sum is the add, so the $I$ bit-serial adders per crossbar go (about 35 % of the DIMM's ABC-visible gates and its widest control nets); on a square array ($R = C$) the adders stay. The crossbar's input protocol (a full plane per cycle, 8 gapless planes) fixes one bit producer per lane per burst cycle, so sharing adders between lanes (an 8-plane hold costs more) or between crossbars (= fewer crossbars at full rate) does not pay. Rejected: rule A (adders everywhere, −20 % gates) and rule B (the add everywhere; a square array would use half its columns per pass: +18–28 % cycles, +32 % energy there, which you called unfair to 128×128 and 256×256). Values and every latency unchanged; EXP passes use $2I$ rows (energy); the pairing adds leave the CLB count. | user |
| 2026-10-23 | **The QK farm is $N_E = d$** (one group per wave; the model on the 48 builds: +0.7–7.1 % cycles, median +2.0 %, energy unchanged, $d$ fewer crossbars, the softmax's input channels 2 → 1). $N_{EP}$ stays $2d$: the PV farm is rate-matched to the softmax's 2 EXP crossbars (2 P windows per pass period = 128 crossbars × 128 products); every smaller $N_{EP}$ overruns the P stream in the model, and the softmax is the second-largest item of the critical path (median 30 %; the projection GEMMs' passes are the largest, 56 %). | user |
| 2026-10-23 | **The DIMM's RTL simplifications with the revision:** the B word register loads once per job and rotates (no next-word register); the drain input is $(e \wedge d_{on}) \oplus s_A \oplus s_B$ with the signs captured at the MSB plane; the root accumulates in right-shift form (no barrel, narrow adders). Values and latencies unchanged (`ip/dimm/spec.md` §4, §10 item 11). | user ("optimize the DIMM logics so it is structurally simpler") |
| 2026-10-23 | **FC is synthesized again** with the bit-plane `gemm_top` and the row-parallel XMLs (32 builds), and gets its own GATE-2 corpus at 64×64 (several row and column tiles, partial extents). | user |
| 2026-10-23 | **The crossbar's R data input pins are swappable in VTR** (`equivalent="full"`, matching the local input crossbar the tile's area pays for); its 7 control inputs and all outputs stay fixed. | user |
| 2026-10-23 | **Execution:** stages 0–3 of the plan (RTL with static gates, the 256×128 smoke, GATE 2 at 64×64) run without a go per step; then a DSE projection page (Fmax and CLB held at the 40-bit builds', memory and crossbars from the model) before the go for the DSE VTR run. The smoke wrapper keeps ports up to 2048 bits as pins (`smoke.WIDE`), so no DSE build gets wrapper logic. | user (plan approved) |
| 2026-10-23 | **The soft-logic trims (options 1–4):** the DIMM drain registers each count once (sign XOR folded into the slice popcount; `OUT_LAT` $10 + [n_s > 1]$); E4 and E8 carry value words (`docs/architecture.md` §3.1: neither end is a crossbar), so the consumers' input corner-turns go; the accumulator's corner-turns A, B and the EXP hold are single buffers (`LOG_GAP` 16, `EXP_GAP` 17), which also leaves one LOG arithmetic. Cycles may grow where a module has slack (the accumulator holds 3–7 % of the critical path). The running smoke (the untrimmed bit-plane RTL) continues as the before measurement; a new smoke follows GATE 2. | user |
| 2026-10-22 | **The 64×64 gates of the bit-plane pass:** the DIMM (16), softmax (18, plus the 128×64 case) and accumulator (19) corpora, the head bring-up (5) and gate H (6), after the RTL of every module (static gates only) and the head's VTR smoke at 256×128 (Rule No. 1). | user |
| 2026-10-27 | **No DAC in the crossbar's area or energy.** The tile's $A_{logic}$ drops `nl_dpe/area_power.py`'s 4 DACs per column; energy never priced a DAC (v2's as-built model, 2026-10-03). | user ("the DAC area and energy are very small. ignorable, usually less than 1% of total area and power consumption") |
| 2026-10-27 | **The crossbar's buffers are counted in bits:** the input buffer holds one plane ($R$ bits), the output buffer the $C$ outputs of $P$ bits. One entry of `area_power.py`'s buffers (0.0003542 mm² per 256 entries) is 8 bits, so a bit costs 0.1729 µm². This replaces two buffers of $\max(R, C)$ entries. One tile changes: 512×128, from 3 × 9 to 2 × 9 (`experiment.md` §5.1). | user ("it is 8 bit output and 1 bit input"; "one entry is 8 bits. I just checked the NL-DPE paper") |
| 2026-10-27 | **The tile change is re-priced on the published VTR results,** an exception to "no interim re-pricing" (2026-10-23). The 512×128 builds keep the CLB, memory, crossbar count and Fmax measured on the 3 × 9 tile, flagged as such, until a re-run on the 2 × 9 tile (your go). The other eight configs keep their tile shape, so only their tile-area attribute changes. | user ("go ahead with steps 1-3 and the re-price") |
| 2026-10-27 | **No VTR re-run for 512×128:** the re-priced results are the DSE's results. Its 10 builds keep the counts and Fmax of their 3 × 9-tile runs, priced with the 2 × 9 tile. 512×64 stays hard to route (FC-2048x256@512×64 routes on 6 of 20 seeds). Supersedes "until a re-run" in the row above. | user ("I dont think the VTR results of 512x128 will change much. and the 512x64 will remain hard to route. so lets just reprice the DSE and republish the pages with updated results") |
| 2026-10-27 | **The breakdowns on the results page** (`experiment.md` §5, "breakdowns"): (1) the area, energy and latency bars are normalized to the lowest config (the $G$ ratio, lowest = 1), not to 100 % each, so a bar shows both its parts and its size against the other configs; (2) every part's share is the geometric mean over the family's workloads, scaled to 100 %, for FC as for attention (supersedes the 2026-10-17 row: FC's share of the summed total); a part that is 0 on a workload has a geometric mean of 0, and the split records where it is absent and its geometric mean where present; (3) the critical path is shown at four stages, GEMM, $QK^T$, softmax and PV, with the controller's start folded into GEMM and the o-carry accumulator into the softmax (its IP's second module, 2026-10-14), instead of by kind of wait and by module; (4, the same evening) below each family's figure, a table of each config's resource counts: the geometric mean over the family's workloads of VPR's CLBs, crossbars (DPEs) and memory blocks (BRAMs), the counts only (user: "I just need the resource count"). | user ("normalize the lowest rather than all to 100%"; "always use geomean"; "we just need the granularity of GEMM, QK^T, softmax, PV. these 4 stages"; "please print out the geomean of resource usage: CLB, DPE, BRAMs of every config across evaluated workloads. Separate them in both FC and attention") |
| 2026-10-28 | **simulator-v2's goal is generality, not RTL exactness.** It must extend to larger workloads and other operator types and be easy to use; a 10–15 % cycle difference against the RTL is acceptable. Analytical calculation and transaction- or event-based simulation are both acceptable; the form is not decided yet. v3/simulator keeps its own rules (2026-10-14). Supersedes the "$T$ exact against v3" premise of the 2026-10-27 draft `docs/simulator_v2.md`. | user ("current simulator is seems like overfitting to the RTL and does not have generalized form to other lager workloads and other type of operators ... I am ok with 10-15% cycle differences compare to RTL, but the simulator should be as extensible as possible, and easy to use") |
| 2026-11-02 | **The result tables name their design, old or new, in the folder and in the file name.** `dse/results/new/{attn,fc}_{vtr,priced}_results_new.csv` are the live tables, the only ones the pipeline reads and writes (`vtr_dse.py`, `run_all.sh`). `dse/results/old/{attn,fc}_{vtr,priced}_results_old.csv` and `critical_path_old.json` are the old design's (the 40-bit port), verbatim copies of git `5287081` / `958ce53` that nothing writes (`data.py --check-old` compares them with git). `dse/data.py` `tablePath(table, design)` is the one place that knows the layout. The derived outputs (rankings, breakdown, critical path, figures, pages) stay in `results/`. The 2026-10-23 row (one set of result files) holds for the live tables. | user ("we should have a good wrapper separate these results. and name them explicitly old and new. especially the csv files"; the layout: old/ + new/, the CSVs) |
| 2026-11-02 | **The workload page's final results rank by $\sqrt{ADP^{FC}\, ADP^{ATT}}$, unnormalized.** Per family $ADP$ = the geometric mean of $A \cdot D$ over its workloads (mm²·µs), each design's configs ranked ascending; no "÷ the worst" or "÷ the best" score. The order is $g$'s (2026-10-28, `experiment.md` §5). The FC breakdown compares two pairs, one variable at a time: 128×64 vs 128×128 and 256×128 vs 256×64 (no per-doubling-of-C table); the attention area split (DPE, CLB, BRAM) at 128×64, 256×128, 512×256 for the largest and the smallest head, old left, new right. | user ("the final results should be sqrt(ADP of FC, and ADP of attention) then rank not the normlaized score"; "i dont like the doubling C table") |
| 2026-11-02 | **The workload page shows an attention head's latency as three phases in cycles: fill + query tiles × cycles per query tile + drain** (`experiment.md` §4.4). A query tile is $S = \min(n, I)$ queries (the RTL's run, $R_b = n/S$ of them), sweeping all keys in key blocks of 16; the four stages work on consecutive key blocks at once, so no per-stage share of $T$ (critical path or busy time) is shown. The page explains the query tile with ViT-B/16 at 128×64 (4 query tiles × 16 key blocks) above the table; the table: the largest and the smallest head at 128×64, 256×128, 512×256, old left, new right. §4.4's names: the fill was the "front", the query tiles the "core". | user ("then we should explain two metrics and give them good self-explained names"; "the total latency is fill + num of query tiles * cycles per query tile + drain"; "should we explain what is a query tile? using a given workload example"; "yes. please do so") |

## Needs you

1. **Review the F0 docs:** `experiment.md`, `architecture.md` and `PLAN.md` (`simulator.md` is done).
2. (resolved 2026-10-15: $N_{EP} = 2d$ in the fixed mapping; the measurements are in the log.)
3. (done 2026-10-15: the softmax R ≠ C case `sm_rc_128x64`, 128×64 crossbars, 1/1 PASS: 1,462 events, 4,421 cycles.)
4. **Cleanup:** run `bash v3/tools/cleanup_f3.sh`. It removes the obsolete copied scripts and o-carry files of F3, the
   five pre-rename files (`att_layer.v` ×2, `tb_att_layer.v`, `run_layer_rtl.py`, `twin_baseline/att_layer.diff`)
   and the old corpus `work/corpus/layer_64x64`.
5. (done 2026-10-14: the softmax GATE 2 corpus, 18/18.)
6. (dropped 2026-10-15: the calibration VTR; there is no pick rule.)
7. (resolved 2026-10-15: VTR on the 72 builds of the fixed mapping.)
8. (resolved 2026-10-15: the final O read-out is outside the cycles; measured 3–22 % of the full cycles, median 11 %.
   Refined the same day: no O read-out at all, item 17.)
9. **Optional:** the FC shapes (Round-1 vs the six models' FFNs).
10. (done 2026-10-14: the accumulator's GATE 2 corpus, 19/19.)
11. (done 2026-10-14: the accumulator's Fmax fixed first, 103.3 → 156.3 MHz.)
12. (done 2026-10-15: gate H 6/6 and the bring-up 5/5 on the final RTL.)
13. (done 2026-10-15: the PV B credit is 4 rows per copy with the X order rule; Decisions. Measurements in the log.)
14. (done 2026-10-15: "layer" renamed to "head"; the old files are in the cleanup script, item 4.)
15. **Head Fmax (2026-10-15, your request): fix 1 gave 129.6 MHz** (from 116.5; log), the QK DIMM's own limit. The final RTL (no O reader) gave 116.4 MHz on seed 11 with the same DIMM path class. Closed: no more VTR runs (you). the VTR smoke gave 116.5 MHz, below every module alone
    (132–156 MHz). Fix 1 (read addresses from slice registers, no cycle change) is in both DIMM twins; the QK DIMM
    alone gave 130.6 MHz, and the head smoke is running. That head smoke predates the $O_8$ memory (17), so the final
    head numbers need one more smoke on the final RTL. The head bring-up 5/5 has since run on the fix-1 DIMM (item 17),
    every event equal; no DIMM corpus run is needed (you). A next limit is expected near the DIMM's own 132 MHz (the
    engine's take-now path).
16. (done 2026-10-16: VTR, pricing, figures; results `experiment.md` §8.) **VTR of the 72 builds (F5), the launch plan in `experiment.md` §6** (updated 2026-10-15, your request: 36
    workers, plus the figures stage): 36 workers, memory-guarded (per-process reserves in a memory budget, syntheses
    60 s apart, at most 12 VPRs); about 300–400 CPU-hours, 10–14 h wall [estimate]; then pricing and the v2-style
    figures (geomean ranking, Pareto front). The driver `vtr/vtr_dse.py` is written and its test ran (log); with the
    tree fixed (item 18) all 72 builds pass the elaboration check. **Launched 2026-10-15 20:30, done 2026-10-16 15:31** (log):
    all 216 seeds; priced and ranked, figures done 2026-10-16 (log).
18. (done 2026-10-15, your go: "fix the tree, run the 64x64 head check": the tree is one wide register in both
    twins; the 64×64 head check with $V = 3$ PASS, every event; the elaboration check 72 / 72. Log.) The finding was:
    **The projections' reduction tree with $V > 1$ (2026-10-15, found by the driver test's elaboration check):** in
    the 21 builds with $d_m > R$ (ViT-B/16 and BERT-base at $R \le 512$, DeiT-T at $R = 128$), Yosys infers
    `gemm_top`'s `tree` array (the registered pairwise adder stages) as a memory with many ports in each of the three
    GEMMs: 24 × 32 bits with 5 read / 12 write ports at $V = 2$, 64 × 32 with 37 / 64 at $V = 3$, 128 × 32 with
    149 / 128 at $V = 6$. The simulator has no memory there; everything else in those builds' memory lists is equal.
    By v2's recorded rule Parmys does not abort on it (more than one port on both sides), but builds it from RAM
    blocks (v2's FC rows with $V > 1$ each show 1 memory block, those with $V = 1$ none). Proposal: in both
    `gemm_top` twins, hold the tree as one wide register vector (each stage's slots as 32-bit slices) instead of a 2-D
    array, so it stays registers; only the $V > 1$ branch changes, but any edit changes every build's circuit hash, so
    it goes in before the launch. `gemm_top` is the locked v2 copy (your 2026-10-14 decision: unchanged), so this
    needs your go; validation by your rule: one 64×64 head run with $V > 1$ (gate H's $V = 3$ head) and the VTR of a
    $V > 1$ build (the DSE's own runs, elaboration first). The FC snapshot's $V > 1$ rows carry that 1 block.
17. **O read-out out of the cycles (2026-10-15, your request): done** as no O reader; E9 = `o_v` + `o_d`
    ($N_{OC}$ × 40 bits) straight from the normalize drain (`acc_spec.md` §10 item 7). No RTL simulation after this
    edit (you); the head VTR smoke on it is in the log. `tb_att_head.v` now takes the E9 windows (2026-10-15, for the
    tree's head check: `o_win.txt`, `+NOWIN`; the first RTL run of E9 passed, log); `tb_softmax_online_acc.v` still
    checks the old row format and must take them before its next run. The architecture page's accumulator tab and its 16 links into
    `softmax_online_acc.v` are stale (rebuilt on request).

20. (done 2026-10-17, by you: the old simulator tree removed with `tools/retire_old_tree.sh`, the refactor committed as
    `c73c4d8`.)
21. (done 2026-10-17, by you: the cleanup script ran and the new layout is committed, `02b3cd9` and `1043cad`.)
22. (done 2026-10-17: the old folders and `reorganize_cleanup.sh` are gone, committed.)
24. (done 2026-10-18: the simulator drains all C columns, your edit, with `colsUsed` restored as the window's valid
    width; the test references follow, your "fix it and update the test references"; the RTL stays. Log of
    2026-10-18.) **The drain rule** Trial: one line in `core/crossbar.py`
    (`OUTPUT_CYC` from C instead of COLS_USED; reverted), the tables in `work/tmp/fulldrain/`. Energy and pass counts
    unchanged on every row (the price already charges the full output side). FC cycles unchanged on all 48 rows (one
    pass per row; the serializer finishes with the useful words). Attention: 22 of 72 builds change, all at C ≥ 128:
    none at C = 64; 4 of 24 at C = 128 (max +13.8 %, JetFormer-150P, a 13-cycle load against a 26-cycle drain); 18 of
    24 at C = 256 (median +26 %; 128×256 +26 to +83 %, the other C = 256 configs up to +62 %). Rankings: both latency vs
    area fronts unchanged; the ADP tie flips to 256×64 first (d 0.478 against 128×64 0.483), its front unchanged; EDAP:
    512×64 and 128×128 swap places 3 and 4 in attention, FC unchanged. To adopt: (1) `dpe_nldpe.v` (sim twin): the drain
    counter from NUM_COLS, `drain_valid` / `data_out` for the first ceil(8 COLS_USED / 40) words only, `dpe_done` after
    the full drain; the VTR twin is a black box, so the 72 VTR builds stay valid; (2) the DIMM converter contract
    (`ip/dimm/spec.md` CONV_IN_LAT row, `dimmTile.py`): a converter of extent K on C columns is paced by the full drain,
    so the port's minimum row spacing grows; the standalone generator overruns today under the rule ("a row at 48 needs
    its burst at 49, the crossbar is ready at 51"), the 72 heads do not (the GEMM row period grows alongside); (3) the
    xbar and gemm case writers still import the v2 kernels, which encode the early-stopping drain: move them onto the v3
    models, or compare pass events against the kernel run at cols_used = C; (4) GATE 2 on iverilog: the crossbar P29
    corpus (162), the GEMM P29 corpus (144), the DIMM 64×64 corpus, the softmax R ≠ C case, the 64×64 head bring-up and
    gate H; (5) re-freeze the equivalence reference (56 of 72 attention reports, 22 rows differ by design), re-price,
    pages, `experiment.md` §8–§9.3. About a session. Order on a go: model + specs, tests, RTL, runs, re-price.

19. **The simulator for sensitivity studies** (your idea, 2026-10-16; 2026-10-17: the refactor delivered S-a as
    `simulator/platform/breakdown.py` + `Report.countsByRole()` and S-d as `simulator/README.md`; S-b and S-c
    remain, on your go). Today the model gives cycles, energy per
    module and term, crossbars and memory blocks for any parameter set, but: (a) CLB count and Fmax exist only from
    VTR, so an area or latency what-if needs hours of VTR; (b) the assumptions of `experiment.md` §9.6 are hard-wired
    (the full-array pass price in `sim/platform/prices.py`, one projection copy, the 40-bit ports); (c) breakdowns are
    not first-class (the projection share in §9 came from parsing the events); (d) each study is a one-off script.
    Proposal, each step on your go and kept simple (one model per module, no new framework):
    - S-a: one breakdown function on the Report: latency by phase (projection stream, core, tail), energy by module
      and term, area by component; `att_rows.py` and `breakdown.py` use it.
    - S-b: the assumptions as named switches with today's values as defaults (pass energy: full array or used
      extent; port width; projection copies; the mapping knobs), plus one sweep script that varies one switch and
      writes a table.
    - S-c: a CLB and Fmax estimate fitted on the 72 VTR builds, its error against VTR reported, for exploration only
      (VTR stays the ground truth).
    - S-d: a readability pass: one short page per module model (what it models, its parameters, its gates) and the
      map of the simulator's layout in `simulator.md`.

23. (done 2026-10-17: choice (b) with the generated files dropped; `main` = `df0c4e3`, pushed by you; log.)
    **Push to `main` (2026-10-17, your request).** The remote `main` is still `86dc189` (4 Oct); no push has
    arrived. A plain push of `att-kernel` sends 128 commits, 8461 objects, 1.78 GB raw (a 545 MB pack, measured 2026-10-17; the
    largest file is 23 MB, so GitHub accepts it). The size is one commit: `e93ce0e`, the first of the 4 commits that
    local `main` has beyond `origin/main`, added 1.7 GB of generated test corpora under `v2/sim/smoke/` because
    `.gitignore` still named the old paths. They are out of the tree now (v2/ is removed) but stay in the history, so
    every clone would download them. Choices: (a) push `att-kernel:main` as it is (full history, ~545 MB, in the remote
    for good); (b) one v3-only commit on top of `origin/main` (210 files, 7.3 MB raw) on a local branch `main-v3`, the
    commits stay local; (c) rewrite the history without the corpora (changes the SHAs the docs cite: `816807b`,
    `c73c4d8`, `d515d8c`). Uncommitted in your tree: the deletions of `sweep.csv`, `sweep.log` and
    `softmax-regular-vs-online.log` (HEAD still has them; a snapshot built from HEAD would too), the untracked
    `arch.info` (a VPR leftover, 143 KB) and `rtl_flow/CLAUDE.md`.
25. **The row-parallel tile, after the area pass (2026-10-22).** Each of these waits for your go:
    - (a) **Republish the regenerated pages.** They are local only so far: the results page (KiVh2rqfLT4ifXSiCMxbeR),
      the stage page, the brief (9yDxh6dUnPuCru5iSPAgB2), the time page, and the pipelines page
      (SXc2GZ3QzTgdjBbWH5HRK7). Their large array is now 512×256.
    - (b) **Re-run `dse/mapping_sensitivity.py`.** It was last run on the 12 configs with the legacy tiles; the brief
      says so where it quotes it.
    - (c) **The RTL pass.** The crossbar twins get R-bit / C-bit ports (both are copied files), and the four modules'
      feeders change. Functional validation is GATE 2 at 64×64 only; the VTR smoke is at 256×128 only, with the
      staged XML. Then the timing pass: the 10-cycle pass and the bit-plane streams.
    - (d) **A modeling question for that VTR run.** The wc data pins stay `equivalent="none"`, although the area now
      pays for a local input crossbar (COFFE, 50 % population), which would let VPR permute them. The CLB models its
      own crossbar as `equivalent="full"`.
    - (e) **The commit.**
26. **Checkpoint C2 of the bit-plane pass (2026-10-22): the model and the docs, before any RTL.**
    - (a) **Review** `ip/xbar/spec.md`, `ip/gemm/spec.md` (new), the DIMM, softmax, accumulator and head specs (each
      §10 lists the changes), `architecture.md` §1–§5, `simulator.md` §3–§4 and `experiment.md` §4.4–§5.
    - (b) **The cycles of the 48 builds:** 1.74–8.15× fewer (median 3.13×) and FC 2.35–8.74× (median 4.50×),
      `work/bitplane/cycles_48.csv`. $T$ now depends on $C$ only, plus one cycle per GEMM tree level. Re-price the DSE
      with them? The rows would then mix the new cycles with the 40-bit builds' CLB and Fmax until a VTR re-run
      (`experiment.md` §8 would say so). Until you decide, three DSE checks fail by design:
      - `check_energy` reads the stored priced rows against the model's new memory bytes (`e_mem`, `e_sm`, `e_acc`,
        `e_total` up to +2.6 %);
      - `config_table --self-test` and `stage_analysis --self-test` hold the 40-bit closed forms and cycles (deferred
        by the plan, as is `pipelines.py`).

      `run_all.sh` would re-price the rows with the new cycles, so it waits for this decision.
    - (c) **The E5 credit now sets the attention block period** (171–175 cycles per block at $S = I$, $d = 64$; the
      score stream needs 128). A third $\log P$ slot (PV `A_SLOTS`, softmax `LP_CAP` = 3) would cut 0–16.2 % of the
      cycles (median 8.4 %; JetFormer-150P 0 %), for one more PV A slot. Held at 2 per the plan; your call.
    - (d) **The accumulator's LOG feed:** corner-turn, $I/8$-lane arithmetic, corner-turn back (`PRE_LOG` = 17, the
      plan's cost line). A full-width arithmetic gives 10 cycles but needs $N_{OC} I$ lanes, about +20k LUT at
      256×128 [estimate].
    - (e) **The QK A transposer** (row frame) exceeds one word per cycle on 18 of the 288 mapping candidates ($P_{proj}$
      = 4 with $N_E = d$, up to 1.6): there the staging credit paces X. The fixed mapping peaks at 0.2. The fix would be
      the window stager's: one write port per A memory.
    - (f) **Carried from C1:** the E8 lane framing (2 lanes); the PV A write ports ($N_{AB}$ = 2 per slice); 25 (d)
      `equivalent="full"`; the go for the copied-file edits (`dpe_nldpe.v`, `dpe_blackbox.v`, `tb_gemm_top.v`).
    - (g) **Predicted memory:** 593 blocks at the 128×128 smoke point, against 376 measured for the 40-bit RTL. The
      accumulator rises 58 → 221, because its plane-word memories are wide and shallow.
    - (h) **The commit.**

    2026-10-23, your answers: (b) no interim re-price; (c) 2 slots; (d) $I/8$ lanes; (f) the copied-file edits and
    the pin equivalence (inputs swappable); FC re-synthesized; a GEMM corpus. The plan
    (`~/.claude/plans/woolly-growing-moler.md`) runs stages 0–3 automatically. The restore point is `8acf73c`.
27. **Stage 4 of the bit-plane plan: the DSE VTR run (2026-10-23).** You asked to review the 128×64 smokes first
    ("stop before the full DSE running"). The items:
    - (a) **Review the smoke results** (the log entry of 2026-10-23 evening): the head at 128×64 runs at 116.0 MHz
      (seed 11) with 17,998 CLB and 429 memory blocks against the previous head (2026-10-16 run)'s 132.1 MHz, 12,887 CLB and 400 at the
      same size; path #1 is 8.6 ns of wire into a PV B-memory read address (the same kind of path as the pre-bit-plane
      head's). The QK DIMM's path #1 is the slice popcount tree's wires (8.96 ns): one register inside the tree would
      about halve it, at +1 cycle of `OUT_LAT` (a spec change), if you want Fmax.
    - (a') (decided 2026-10-26: VPR is the reference, the prediction an estimate, no gate; decision row.) **The memory-block gate for stage 4:** VPR's packer lands within a few blocks of the model's prediction
      (QK 75 vs 72: three 64×128 memories took 8 blocks instead of ⌈128/20⌉ = 7; PV 224 = 224; the head 429 vs 442:
      73 memories packed of 75 elaborated, the rest trimmed widths). Proposal: the driver accepts VPR's count within
      ±5 % of the model (the elaboration's memory list stays an exact gate) instead of `equal`.
    - (a'') **The stale projection page** (artifact SyaqHcS817G89Uy7FR5j1N) carries $N_E = 2d$ and the adders in
      logic; it is superseded by stage 5's results rather than regenerated.
    - (a'''') (resolved 2026-10-25: the check runs in `run_all.sh` again and passes on regenerated tables, log entry 18:30.) **`dse/check_energy.py`'s table check fails until stage 5:** the published tables carry the pre-2026-10-23
      traffic price; its price check (`--prices-only`) passes.
    - (a''') (resolved 2026-10-25: the pipeline's pinned checks are data-derived; run it on complete VTR tables or via `DSE_RESULTS` on a scratch copy, log entry 18:30.) **`run_all.sh` completes only after stage 5:** the published rows were priced by the pre-bit-plane model;
      the current model regenerates different numbers and the results page's assertions fail (it happened once on
      2026-10-23 during the wording audit; the 24 tracked result files were restored from `HEAD`, byte-identical).
    - (b) (given 2026-10-23 21:23: you launched it yourself with `--jobs 48`; relaunched detached at 21:26 after the
      terminal interrupt killed the foreground launch; driver pid 3407780, watcher pid 3408988: Status and the log.)
      **The go for stage 4:** `python3 v3/dse/vtr_dse.py` on the 90 builds (54 attention + 36 FC; 64×64 joined the
      design space on 2026-10-23), seeds 11, 13, 17, largest first, in the
      background (about 1–2 days and 0.3–0.5 TB [estimate]). Before it, archive the 276 GB of previous builds (the 2026-10-16 run) in
      `work/vtr/dse/` (your rm). The smoke's folder is for the circuit before the accumulator fix (no netlist change
      at $SO = LN$), so stage 4 synthesizes BERT-Tiny at 256×128 again.
    - (c0) (done 2026-10-23 evening, by you: the moves ran; every gate passes on the new layout, see the log.) **The git moves** (one folder, one set of files):
      `git rm -r -q v3/vtr/arch && git mv v3/vtr/arch_rowpar v3/vtr/arch`, then
      `git rm -q v3/dse/results/attn_vtr_bitplane.csv v3/dse/results/fc_vtr_bitplane.csv`, then
      `git rm -r -q v3/dse/results/projection v3/dse/results/compare v3/dse/projection.py v3/dse/compare_page.py`;
      then the gates run on the new layout.
    - (c) (`cleanup_workdir.sh --go` ran before your launch: the previous run's folders and the stopped smokes are gone,
      1.5 TB free. `cleanup_bitplane.sh` is still to run: its dry run lists the retired files.) **The cleanups:**
      `bash v3/tools/cleanup_workdir.sh` (dry run), then `--go`: the previous run's 248 build
      folders (280 GB) and the stopped smokes, before the sweep; and `bash v3/tools/cleanup_bitplane.sh` (dry run,
      then `--go`): the retired source files.
    - (d) (done 2026-10-23 evening: `4dbeafb` the bit-plane RTL through the DIMM revision and the port price, `5ebcb92`
      the 9 configs and the single arch folder; pushed by you, `origin/main` = `5ebcb92`.)
    - (e) **After both drivers exit** (the sweep, pid 3407780, and the fix run of the two JetFormer-150P builds, pid
      3471614): run `python3 v3/dse/vtr_dse.py --build JetFormer-150P@256x256 --build JetFormer-150P@512x256` once
      (every step is skipped as finished). It merges the two builds' rows into `dse/results/attn_vtr_results.csv` in
      place of the failed rows the sweep's driver keeps writing for them (the fix run's own CSVs go to `work/tmp/fix/`,
      so the two drivers never write the same file). Folders: the 52 other attention builds carry the pre-fix circuit
      hash, the two re-run builds the fixed one (`jetformer_150p_256x256_2822b0ffd19e`,
      `jetformer_150p_512x256_38443a5ea6c8`), the FC builds are unchanged (no accumulator in their circuit). **Never
      launch the driver bare on this design again:** it would redo the 54 attention builds under the new hash.
    - (f) (decided and done 2026-10-26: seeds 11, 31 and 47, decision rows; the runs below.) **One FC build has a single counted seed:** FC-2048x256@512x64 (V = 4, H = 4, 16 crossbars of the 512-row
      tile, 2,311 I/O pins: the 2,048 activation planes are pins in a standalone synthesis). Seeds 13 and 17 ended
      "Circuit is unroutable with a channel width factor of 300" after 50 router iterations with 43 overused
      routing nodes (0.003 %); seed 11 routed: 290.9 MHz, 94 CLB. The row carries `ok` 1, `seeds` 11 and the note.
      Every other FC row (35) and every attention row so far has its three seeds. Your call for stage 5: keep the
      one-seed Fmax as the row's value (flagged), or route two more seeds for this build only (minutes each, e.g.
      19 and 23; a departure from the fixed seed set), or leave the build without an Fmax. A wider channel for one
      build would break the fixed W = 300 of the method and is not proposed.
      **Run 2026-10-26 11:48–11:59** (`dse_resume.py --rerun --only FC-2048x256@512x64 --seeds 19,23 --driver-pid 0`):
      seed 19 unroutable after 335 s (25 overused nodes), seed 23 after 286 s (13), so 1 of 5 seeds routes (seed 11,
      after 29 of the 50 router iterations); the build is at the edge of routability at W = 300 (13–43 overused nodes
      on the four that fail). The table keeps seed 11's 290.9 MHz, flagged, and both pages name the build. **Open:**
      keep it so (recommended: one shape of four at one config; a ±5 % Fmax change moves 512×64's FC $G_D$ by about
      ±1.2 % and no front), or measure the build's minimum channel width on the failing seeds for the record (VPR's
      search, minutes; the reported Fmax stays the W = 300 one), or relieve the routing in the RTL (every FC build
      re-run; not proposed).
      **Cause, as far as VPR's reports show (12:40; you: "are you sure it uses the same template or RTL source?"):**
      the circuit is the template's: the 36 FC circuits carry one `gemm_top` body (= `ip/gemm/rtl/vtr/gemm_top.v`) and
      one wrapper template (numbers only differ); every folder hash = circuit + the arch XML VPR read; VPR's netlist
      statistics equal the V = 4 siblings' (1,803 FFs; 1,822 / 1,811 / 1,808 LUTs at C = 64 / 128 / 256). The channels
      are not full: the routed seed's busiest channel holds 186 of 300 tracks, as its neighbours (FC-2048x256@256x64
      176, FC-512x512@512x64 192). The failed seeds stall at 13–95 overloaded wires for ~40 passes (neighbours reach
      0 in 10–14), and VPR's failure report puts those wires in one vertical column per seed (x = 38, 22, 54, 38), the
      column of the tallest stack of crossbar tiles in VPR's placement (6–7 of the 2 × 9 tiles; the routed seed's
      busiest channel is in its 6-stack too). The 75 × 75 chip (sized by the 2,311 pins) has 40 sites in 5 columns,
      and the placer stacks the 16 tiles in the central ones. No other build stacks more than 4 of these tiles
      (FC-512x512@512x64 and FC-256x512@512x64: 8 tiles on a 38 × 38 chip with 8 sites; FC-2048x256@512x128: 4, once
      6 of its 3-wide tiles, routed); FC-2048x256@256x64 stacks 11–12 of its 2 × 5 tiles and routes. Why six stacked
      2 × 9 tiles jam is inside VPR's routing graph (not analysed, the rule). Scripts `work/tmp/fc_route_table.py`,
      `fc_chan_table.py`. Likely reading (consistent with every build compared, not proven): the 2-wide 512-row tile
      puts the most input pins on each edge spot of the 9 tiles (519 over 22 spots, 23.6; a CLB side has 15, swappable
      in groups of 15), the tile's data pins are not swappable (decision 2026-10-23), and each pin is reached from 45
      of the 300 tracks beside it (Fc_in 0.15); a 6–7 tower of these tiles runs out of the tracks that reach its pins.
      **More seeds, 2026-10-26 14:20 (you: "spawn all the primes seeds and collect the fastest 3 seeds results"; the
      pick, asked before the results: seed 11 + the first two routed prime seeds to finish):** the 15 primes 29–89 run
      in parallel, `work/tmp/par_seeds.py` (dse_resume's seed step per thread, the CSV and failures log under a lock),
      pid 3991547 (`work/dse/par_seeds.pid`, own session), log `work/dse/dse_resume.log`. **Done 14:37:** 5 of 15
      routed: 31 (63 s, 266.8 MHz), 47 (79 s, 259.5), 29 (81 s, 282.4), 41 (103 s, 274.3), 67 (178 s, 274.3); 10
      unroutable (37, 43, 53, 59, 61, 71, 73, 79, 83, 89; 167–993 s). The row counts 11, 31 and 47: 272.4 MHz
      (log 14:50).
    - (g) **Two VPR seeds of the 512×256 heads were killed by the server's RAM watchdog** (your report: "Process
      4169366 killed ... 4152374 killed ... consuming high RAM"): DeiT-T@512×256 seed 17 (exit 137 after 1 h 26 min,
      peak 16.7 GiB) and BERT-Tiny@512×256 seed 13 (exit 137 after 1 h 27 min, 17.4 GiB), both NOT COUNTED. Cause: a
      VPR of a 512×256 head (64k CLB, 216 crossbars) needs 17.6 GiB and 2.6 h per seed; the gate's VPR reserve is
      1.25× the largest peak measured so far in the run, and before the first such seed finished it knew only 8–10 GiB
      peaks, so it admitted seven VPRs at once (about 115 GiB with the ABCs) and the machine ran out. Since 21:00 the
      reserve is 22 GiB (BERT-Tiny@512×256 seed 17: 17.58 GiB) and the gate holds 3–4 VPRs. Recovery after the sweep,
      on your go, with the new tool `dse/dse_resume.py` (log entry of 21:30): `python3 v3/dse/dse_resume.py --rerun
      --after-pid 3407780` runs the two seeds again in their existing folders (the netlists are there; a plain
      `--build` rerun would re-synthesize 20 h under the new hash), one at a time once the sweep's driver has exited
      and 40 GiB are free, about 2.6 h and 17.6 GiB each, and rewrites their rows. The unroutable FC seeds (27 (f))
      are skipped by default (`--force` retries them). **Started 2026-10-25 09:48 on your go** ("can we start the two
      killed seeds now?"), beside the running sweep since 61 GiB were free: `dse_resume.py --rerun --only
      BERT-Tiny@512x256,DeiT-T@512x256`, pid 454723 (`work/dse/dse_resume.pid`), log `work/dse/dse_resume.log`; VPR
      only, one seed at a time (BERT-Tiny seed 13 first, pid 454794), 3–8 h each at this contention [estimate].
      **Done 16:33:** BERT-Tiny@512×256 seed 13 → 74.6 MHz (3 h 16 min, 18.0 GiB), DeiT-T@512×256 seed 17 → 75.1 MHz
      (3 h 28 min, 17.9 GiB); both builds now have their three seeds in the table (79.7 and 70.6 MHz mean), `ok` 1,
      "recovered" lines in `work/dse/dse_failures.log`.
      **A third kill, 2026-10-25 17:18** (your report: "Process 654877 killed"): BERT-base@256×256 seed 13, exit 137
      after 2 h 25 min at 18.0 GiB. The machine is shared: at 19:16 another user's eight Vivado jobs held 35 GiB beside
      our four VPRs (68 GiB), 107 of 125 GiB used, 17 GiB available; the watchdog takes the largest processes, ours.
      The gate holds the three waiting seeds (it needs 38 GiB available); the four running ones cannot be protected.
      Recovery as before: `dse_resume.py --rerun --after-pid 3407780` once the driver has exited (VPR only, one seed at
      a time, 40 GiB free). Also fixed: the watcher's "running for" of a seed came from its flow.log, which the driver
      resets when it queues the seed, before the wait at the gate; it now comes from the process (restart, pid in
      `work/dse/dse_watch.pid`).
      **Queued 19:24 on your go** ("shall we re-launch the killed process?"): `dse_resume.py --rerun --after-pid
      3407780`, pid 1530014 (`work/dse/dse_resume.pid`): it waits for the driver's exit and 40 GiB free, then redoes
      every killed seed left (VPR only, one at a time) and writes the rows. Fixed first: the tool now re-reads each
      stage's state after the wait, so a seed the driver finishes meanwhile is left alone (self-test case added).
      **Order of the finish (you, 19:30): the full pricing and evaluation run only when every result is in, the redone
      killed seeds included.** So: the driver exits → the queued resume tool redoes the killed seeds → the merge of
      the two fixed rows and `dse_resume.py --scan` → `bash v3/dse/run_all.sh` → the write-up. No pricing on a
      partial table. (Done 2026-10-26 08:20: the log entry of 08:20.)
    - (h) (done 2026-10-26 15:40: the write-up and commit `a4cca72`; your push.) **After the results (2026-10-26):** 27 (a') decided (VPR is the reference) and the two pages published
      (https://claude.ai/artifact/KiVh2rqfLT4ifXSiCMxbeR, https://claude.ai/artifact/Bav6WbouBVykbYQ2sMhN12; private).
      Open: 27 (f) after the extra seeds (above); the write-up of `docs/experiment.md` §8–9 on the new results (the
      pages' prose is already computed from the data); the commit of the results, the pipeline changes, the watcher
      and the resume tool (45 files changed or new since `5a4d4a8`), and your push.
28. **The tile logic of 2026-10-27 (buffers in bits, no DAC): re-priced.** (a) and (b) are closed; (c) is open.
    - (a) (decided 2026-10-27: no re-run, Decisions; the text below is kept for the record.) **The 512×128 VTR re-run
      on its 2 × 9 tile:** 10 builds (4 FC + 6 attention).
      - Today's rows keep the CLB, memory and Fmax of the 3 × 9 runs.
      - The new tile has 512×64's pin density, 23.6 input pins per edge spot (21.6 on 3 × 9). That density left
        FC-2048x256@512×64 routable on 6 of 20 seeds, so a seed may fail here too.
      - The XMLs were regenerated, so every build's run hash (circuit + XML) changed. A run must name its builds:
        `vtr_dse.py --build SHAPE@512x128` (each of the 10).
      - Check how the CSV is rewritten before the run: the other 80 builds' folders carry the old hashes.
    - (b) (done 2026-10-27: ADP version 24, EDAP version 5.) **Republish the two pages** with the re-priced results;
      the lede says that 512×128's builds ran on the 3 × 9 tile.
    - (c) (done 2026-10-27: `23e47e2`, 49 files; your push: `! git push origin main`.) **The commit** of the rule,
      the re-price and simulator-v2 (with the uncommitted work of 2026-10-26/27).
      - Your simulator-v2 work in progress is in it (`core.py`, `gemm.py`, and the new `utils.py` that `gemm.py`
        imports).
      - Left out: the empty `simulator-v2/dimm.py` and the strays `arch.info` and `rtl_flow/CLAUDE.md`.
29. **simulator-v2's form** (Decisions 2026-10-28: general and easy to use, 10–15 % on cycles). The draft
    `docs/simulator_v2.md` of 2026-10-27 assumed exactness against v3, and will be rewritten once you pick:
    - the timing form (analytical, a tile-level pipeline, or transaction/event-based);
    - the first operators and workloads beyond today's head and FC;
    - who writes what.
30. **The close of the DSE stage (2026-11-03): commit, push, one republish.** Each step waits for your go. (a) and
    (b) are done (your "commit and push please"); (c) and (f) are done; (d) and (e) are open.
    - (a) **Commit 1, the DSE work** of 2026-10-27 (late) to 2026-11-03 (done: `38d7aa7`, 70 files; the four tables
      went in as renames to `results/new/`):
      - the docs: `CLAUDE.md`, `memory.md`, LEDGER, `PLAN.md`, `README.md`, `experiment.md`, `dse/README.md`;
      - `dse/*.py`, `run_all.sh`, `results/` (with the staged deletions), `simulator/README.md`,
        `simulator/platform/rows.py`, `simulator/tests/ref/README.md`;
      - `tools/copies.py`, `check_twins.py` and `f1_check.py` (comments and docstrings only, (f)),
        `cleanup_bitplane.sh` (its list, (f)), and `tools/cleanup_results_layout.sh` as a record;
      - the 16 deletions of (f), once you run its `--go` (`git rm` stages them).
    - (b) **Commit 2, your simulator-v2 work in progress:** `simulator-v2/` and the draft `docs/simulator_v2.md` of
      2026-10-27. The LEDGER cites that draft (Decisions 2026-10-28, 29), so committing it keeps the reference live.
      Done: `e971c1c`, 9 files.
    - (c) **Left out**, as on 2026-10-27: the strays `arch.info` (a VPR leftover, 140 KB; `! rm arch.info` removes it)
      and `rtl_flow/CLAUDE.md`.
    - (d) **Your push:** `! git push origin main` (origin/main `5a4d4a8`; main 9 commits ahead).
    - (e) **Republish the EDAP page** (version 5 → 6), the two text lines of Status 2026-11-03.
    - (f) **Done 2026-11-03 (your `bash v3/tools/cleanup_bitplane.sh --go`):** the 16 files are git-removed and
      staged, which makes 20 staged deletions with the four old-path tables. The gates after it all exit 0:
      - copies 26/26, check_twins and its self-test, lint_rtl (7 VTR twins), check_head_params;
      - `f2_check`, `checkEquivalence` ALL EQUAL, the `data` self-test, `--check-old` 5/5.

      Logs are in `work/tmp/gates_2026-11-03/after_go/`. The record, from before the run: the script then
      removed 16 retired files, not 18. The list wrongly held the two case generators, `ip/xbar/tb/gen_cases.py` and
      `ip/gemm/tb/gen_gemm_cases.py`. `simulator/tests/corpus.py` runs them to rebuild the v2 corpora that
      `testCrossbar` and `testGemm` (F2) read. With them gone, F2 would fail on a fresh `work/`. Proof, in a copy of
      `v3/` without the 16 files and without `work/corpus` (`work/tmp/cleanup_check_2026-11-03/`):
      - `f2_check` ALL PASS, with the four corpora regenerated;
      - check_twins, check_head_params and copies 26/26 pass;
      - lint_rtl passes, with 7 twins;
      - `f1_check --steps lock,twins,selftests` ALL PASS (17/17 self-tests, 0 accesses outside `v3/`, 507 s). Its
        probe step needs `softmax_study/` beside `v3/`, and its rtl step is an iverilog run, so neither ran in the copy.
      - Nothing else names the 16 but the copies lock and table (records), a locked v2 kernel's comment
        (`oracle/v2_kernels/ocarry_sim.py`), dated history in `memory.md`, and the v2 originals' paths
        (`v2/sim/...`) in `architecture.md`, `acc_spec.md` and `PLAN.md`.
      - Four sentences that read as current are now worded to hold before and after `--go`: `check_twins.py`'s
        docstring (the DPE runner ran this gate), `f1_check.py`'s regen docstring and `CORPORA` comment (the two
        generators are kept, for F2), and two `PLAN.md` F1 bullets. With the 16 gone, two kernel copies are left
        that F2 uses (`nldpe_sim`, `gemm_sim`); the other eight are imported by nothing outside the kernels, and F1
        still runs their self-tests.

## Log

- 2026-10-12: v3 created: `README.md`, `PLAN.md` draft, `docs/mapping_tiling.md`, `.gitignore`.
- 2026-10-13: six-shape set recorded (`v2/experiment/dse/plan.md` §3.1, now moved to `docs/experiment.md` App. A).
- 2026-10-14: F0 docs written (first drafts).
  - Correction to an earlier note: `gemm_top` has had the P29 extent since 2026-10-08 (commit d515d8c: default corpus
    16/16, P29 corpus 144/144), so no `gemm_top` P29 work is pending.
  - Finding: the PV farm could not be halved inside the then-current tile RTL (its multi-channel write guard,
    $N_{EP}/B_{kv}$ a multiple of $N_{EXP}\,d/B_{kv}$). The 2026-10-12 farm measurement had halved both farms in the
    model only.
- 2026-10-14: architecture redesigned with you (`docs/architecture.md`, rewritten as new work).
  - Changes:
    - the head without an output projection;
    - general modules with row-major ports and push + credit edges;
    - projections on `gemm_top`, with the LOG conversion in the DIMM;
    - the o-carry as `softmax_online_acc`;
    - the extent rule;
    - 16-crossbar DIMM slices.
  - Slices [derived, RTL estimate]:
    - the worst fan-out drops from 16,384 to 2,688 sinks per control bit;
    - the worst per-slice operand write rate is 0.76 words per cycle, so $P_{proj} = 4$ is no longer throttled;
    - with one write port per slice, the PV farm halving guard above no longer applies: $N_{EP} = d$ fits at
      $I \ge 128$.
  - $B_{kv} = 16$ re-derived as the only value legal on every candidate: $B_{kv} \le d$, and the DIMM guard
    $NG \le W_K$.
- 2026-10-14: `docs/experiment.md` updated to the new architecture:
  - the row unit and the parameter list;
  - the crossbar formula $P_{proj}(3V + 3)$ + engine;
  - the reasons for $B_{kv}$ and $N_{EP}$;
  - the procedure.

  `docs/simulator.md` written. `PLAN.md` and `README.md` updated: rules R1–R7, layout, reuse, phases F0–F6,
  decisions.
- 2026-10-14: `simulator.md` reviewed by you. Recorded:
  - the platform decision: `simulator.md` §4.2 (the pass formula in `BUF` and `P`, the output stage taken from the
    platform), §4.7 and §10; `PLAN.md` decision 12 and its reuse row;
  - the speed targets, accepted with the document;
  - two stale lines removed (`PLAN.md`'s last line, `simulator.md` §10 item 3).
- 2026-10-14: **F1 done** (copy with provenance; the check agreed with you: no full iverilog launch).
  - 70 files copied into the layout: 59 byte for byte, 11 with path lines only (`tools/copies.py`, sha256 lock
    `tools/copies.lock`). All ten v2 kernels are in `sim/v2_kernels/` because the copied case writers import them
    (`PLAN.md`, as-built notes).
  - Run `f1_run1` (`v3/work/f1/f1_run1/summary.txt`):
    - copy lock 70/70; twin gate (`tools/check_twins.py`) ALL PASS, the twin diffs equal v2's recorded baselines;
    - copied self-tests 19/19 PASS;
    - 7/7 default corpora regenerated by the v3 copies byte-identical to the v2 generators' (1,196 GATE-1 cases);
    - RTL, one 64×64 case per harness, 6/6 PASS (dpe, gemm, tiled DIMM, online softmax, o-carry, FIFO).
  - The isolation probe raised 7 false flags (it read `+VDIR=` arguments as repo-root paths). Fixed, with
    regression cases in its self-check. F1 stands on this run (no re-run) as you moved on to F2.
- 2026-10-14: **F2 done** (simulator S0 + S1, Python only). Run `f2_run1` (`v3/work/f2/f2_run1/summary.txt`), ALL PASS:
  - core: a hand-computed source → relay → sink chain on push + credit edges; 8 random step orders identical;
    composition == flattened; dropped credit → deadlock; send without credit, order, early credit, unconnected and
    mismatched ports rejected; stages at their edges; the model stack loads no oracle, v2 kernel or pricing module;
  - `Xbar`: the v2 crossbar corpora, 258 cases (96 default + 162 P29): values, cycles and every pass event equal;
    216 closed-form sweeps == `nldpe_sim.cycle_model`; 200 readiness sequences == `pass_engine`; mutants 5/5;
  - `gemm_top`: the v2 GEMM corpora, 160 cases (16 + 144 P29): bytes, the S probe, cycles and every row event equal;
    900 points == `gemm_sim.cycle_model` (both extents); structure == the RTL (parameters, port signals, derived
    values, extent guard); timing-only and random order identical; mutants 3/3;
  - the 48 FC rows of the v2 snapshot: every column equal (15 integer exact, 8 float within 2.2e-16 relative);
  - isolation: 0 accesses outside `v3/`.
  - Finding: v2's closed form uses $\lceil rows \cdot P / BUF \rceil$ load cycles, the RTL
    $\lceil 8\,rows / BUF \rceil$; equal at $P = 8$ (`simulator.md` §8, as built).
- 2026-10-14: rule R8 (you): testbenches preload the weights, never strobe them (`PLAN.md` R8, `architecture.md` §7,
  `simulator.md` §4.8). Checked against the copied testbenches: every one measures from after programming (dpe and
  GEMM from the first activation word, the tile from each `start`, the o-carry from its origin `tc = 0`), so the
  preload changes no measured number. No testbench is edited and nothing is run yet; the four that still strobe are
  listed under Status.
- 2026-10-14: **F3, module 1: the tiled DIMM** (`dimm_tile_top`). You: one module at a time, RTL simulation on
  64×64, VTR smoke on 128×128.
  - Spec `ip/dimm/spec.md`: ports, named latencies, decision rules, §10 refinements (`architecture.md` §4.4 updated
    to match).
  - Model `ip/dimm/model.py` (`DimmTile`), case writer `ip/dimm/cases.py`, tests `ip/dimm/test_model.py` ALL PASS
    (`v3/work/f3/logs/dimm_model.log`):
    - GATE 1 on 243 cases;
    - 30 configurations equal v2's `tile_cycle_model` (idle = v2 `occ` + 1);
    - the 432 DSE candidates are inside the domain (worst window-frame write rate 0.76);
    - timing-only and random order identical; mutants 9/9.
  - RTL: sim twin `ip/dimm/rtl/sim/dimm_tile_top.v`, VTR twin `ip/dimm/rtl/vtr/dimm_tile_top.v`.
    - Twin gate ALL PASS (baseline `tools/twin_baseline/dimm_tile.diff`: 11 hunks, weight path only).
    - `tools/lint_rtl.py`: no runtime products in the DIMM.
  - Testbench `ip/dimm/tb/tb_dimm_tile_top.v` (R8 preload) and runner `ip/dimm/tb/run_dimm_rtl.py`: bring-up 5/5 PASS
    on 64×64, every port event equal to the model's (`v3/work/f3/bringup/`).
  - Corpus: `ip/dimm/gen_cases.py` wrote 16 GATE-1-certified cases (10 QK + 6 PV) to `v3/work/corpus/dimm_64x64`. The
    RTL run is not launched; it waits for you.
  - Forked from v2: the sim and VTR RTL, the testbench and the twin baseline. They are out of the copy lock; their v2
    sha256 start points are in `tools/copies.lock`. v2's two DIMM case scripts are obsolete (`tools/cleanup_f3.sh`,
    user-run). Copy gate 64/64 OK + 6 forked.
  - VTR smoke (`v3/vtr/smoke.py`): 128×128, seed 11, route channel width 300, `clock.sdc`. The point is BERT-Tiny:
    $n = 128$, $d = 64$, $N_E = N_{EP} = 128$, $P_{proj} = 1$.

    | point | `dpe` at elab / expected | `wc` placed / expected | Fmax (MHz) | CLB | memory | DSP | wall |
    |---|---|---|---|---|---|---|---|
    | QK | 130 / 130 | 130 / 130 | 132.3 | 8,991 | 88 | 0 | 66 min (ABC 59) |
    | PV | 129 / 129 | 129 / 129 | 140.6 | 5,090 | 216 | 0 | 10 min |

    - Nothing is optimized away. All 16 inferred memories per point have legal shapes.
    - QK critical path, 7.56 ns: a slice leader's `MSB_SA_Ready` → `leader_ready` → the controller's feed decision
      (v2 `dimm_tile_ctrl`) → a register. It has 3 LUT levels and 6.95 ns of routing. The 100 worst paths lie in
      7.56–6.62 ns and start at many registers.
    - PV critical path, 7.11 ns: one register → two adders in series → 5 LUT levels → a register. 84 of the 100
      worst paths start at that register; it is not yet mapped back to its RTL signal.
    - Runs: `v3/work/vtr/dimm_tile_top_{qk,pv}_bert_tiny_128/` (`result.json`, `s11/`).
  - GATE 2 on the corpus (your approval): **16/16 PASS** in 194 s, 4 jobs (`v3/work/f3/gate2_run1/`, summary
    `v3/work/f3/logs/gate2_run1.out`).
    - Every case: the testbench reports 0 errors (values, memory images, slices in lock step, converter overrun,
      protocol), and every event line equals the model's (68–270 events per case).
    - `DimmTile.BASIS` = "rtl-pinned".
- 2026-10-14: **DIMM closed** (you accepted the recommendation).
  - Removed from the RTL gates (`architecture.md` §7–§9, `PLAN.md` R8): the RTL mutants, the credit-never case, the
    runs at the 432 candidates' parameter sets, and the weight-strobe case. D1 stays as the memory-image check inside
    every D2 case. Reasons in `architecture.md` §7.
  - The strobe case was my addition when R8 was written down, not your words; the R8 decision row is corrected.
  - The §9 fan-out risk did not show up: QK's path #1 runs from a slice's crossbar 0 to that slice's own controller
    (`dimm_tile_ctrl` sits inside `dimm_slice`), not across the farm.
  - Not done (optional): a few-second check that the RTL runner reports a changed event line; the runner's event
    comparison has not yet been seen failing on the RTL.
- 2026-10-14: **F3, module 2: the online softmax** (`softmax_online_top`; your go).
  - Spec `ip/softmax/spec.md`: ports, named latencies, the tile gate, the packer, the run control; §10 refinements of
    `architecture.md` §4.5 (E6 one row per window; carry passes $S \times S$; the gates in the input reader with one
    idle cycle between tiles; `done` after the last E7 word; `rd_m` dropped). `architecture.md` §1, §3.3, §4.5 updated.
  - Model `ip/softmax/model.py` (`SoftmaxOnline`; processes arm, tile, blk, run), case writer `ip/softmax/cases.py`,
    tests `ip/softmax/test_model.py` ALL PASS (`v3/work/f3/logs/softmax_model.log`):
    - GATE 1 on 210 cases (every stage and every sent value == `softmax_online_ref`, every run);
    - the core fed v2's stream schedule == v2 `softmax_online_cycle_model` (used extent) on 466 configurations;
    - every event recomputed from spec §5, each gate term binding somewhere;
    - the 144 DSE softmax instances inside the domain; values off and random order identical; mutants 17/17.
  - RTL, both twins: the input stage (FIFOs, reader, packer), the tile gate and credit counters, the output framing,
    the E7 read-out, P29 extents. The 7 runtime-indexed products of v2 rewritten as shifts and one-hot muxes;
    `tools/lint_rtl.py` now lints the softmax twin strictly: 0 products. Twin gate ALL PASS, its self-test ALL PASS
    (baseline `tools/twin_baseline/softmax_online.diff` re-recorded: only the sim twin's `dpe` line changed).
  - Testbench `ip/softmax/tb/tb_softmax_online_top.v` (R8 preload; replays the model's sources, reactive sinks,
    EV lines) and runner `ip/softmax/tb/run_softmax_rtl.py`.
  - Bring-up on 64×64 (`v3/work/f3/softmax/bringup`, `bringup_rtl2`): **5/5 PASS**, every event equal to the model.
    It found one bug of mine: the row-group base `(p_ra >> RL) << (RL + 3)` was computed at the row index's width and
    overflowed to 0 (every event still matched; the log P values of row group 1 on did not). Fixed in both twins.
  - VTR smoke (`v3/vtr/smoke.py --module softmax --point bert_tiny_128`): 128×128, seed 11, BERT-Tiny ($S = N = 128$,
    `S_CH` = 2, $N_{EXP} = 2$):

    | `dpe` at elab / expected | `wc` placed / expected | Fmax (MHz) | CLB | memory | DSP | wall |
    |---|---|---|---|---|---|---|
    | 4 / 4 | 4 / 4 | 140.3 | 1,365 | 14 | 0 | 6 min |

    - 12 inferred memories, all 1R1W: 2 input FIFOs (512 × 40), 10 store lanes (416 × 8).
    - Path #1, 7.13 ns: one register → 5 LUT levels → a subtractor → 2 LUT levels → a register; all 100 worst paths
      start at that register (one cone, not mapped to its RTL signal). v2's twin measured 121–142 MHz.
    - A first launch ran on the twin before the bug fix and was stopped (explicit PIDs).
  - Corpus: `ip/softmax/gen_cases.py` wrote 18 GATE-1-certified cases to `v3/work/corpus/softmax_64x64`.
  - GATE 2 on the corpus (your approval): **18/18 PASS** in 15 s, 4 jobs (`v3/work/f3/softmax/gate2_run1/`, summary
    `v3/work/f3/logs/softmax_gate2_run1.out`). Every case: 0 testbench errors (values on E5 / E6 / E7, no gap inside a
    window, word counts, one done per run, credits granted before every tile and start), and every event line equals
    the model's (55–1,574 events per case). `SoftmaxOnline.BASIS` = "rtl-pinned".
- 2026-10-14: **Simulator refactor** (your request: the models were too loose; general, simple code).
  - Your question: were the cycle counts checked against the RTL? Yes, through the event comparison (each event is
    a cycle stamp, and gapless windows fix every word), but the totals were never shown. From the GATE 2 logs: 34/34
    cases with equal total cycles (`v3/work/f3/logs/cycles_model_vs_rtl.txt`).
  - Cause of the looseness: the GEMM model was built from the stages, but the DIMM and softmax models hand-coded their
    timing (about a dozen inline `max` rules each) and used none.
  - `sim/stages.py` gained `ready` (a decision), `Serial` (one unit at a time), `Buffer` (entries in rotation, overrun
    check) and `Repack` (a byte stream re-cut into words), with edge tests in `sim/tests/test_core.py`.
  - `ip/dimm/model.py`: converters, writers (`Serial`), staging buffers and slots (`Buffer`), the farm; the job
    decision by `ready`. `ip/softmax/model.py`: the reader (`Serial`), the packer (`Repack`), the gates by `ready`.
  - GATE 2 runner: one shared `tools/rtl_gate2.py` (self-test ALL PASS); a case passes on the testbench's PASS, equal
    events and equal total cycles. `case.json` now carries the plusargs and every port's words per window. The two
    module runners are thin wrappers.
  - Checks (logs `v3/work/f3/refactor/`):
    - both model suites ALL PASS (DIMM mutants 9/9, softmax 17/17); core, crossbar, GEMM and FC tests ALL PASS;
    - the DIMM corpus (16), the softmax corpus (18) and the softmax bring-up (5) regenerated: every file byte for
      byte equal to the sets the RTL ran on, except `case.json` gaining the two keys;
    - the stored RTL logs re-checked against them (`--recheck`, no simulation): 16/16, 18/18, 5/5 with equal events
      and equal cycles.
  - The DIMM bring-up sets (`v3/work/f3/bringup/`) came from an unsaved inline script and keep the old `case.json`;
    the corpus covers their configurations.

  - Forked from v2 (out of the copy lock; start points in `tools/copies.lock`): both RTL twins, the testbench, the twin
    baseline; v2's two softmax harness scripts are obsolete (`tools/cleanup_f3.sh`). Copy gate 58/58 OK + 12 forked.
- 2026-10-14: **F3, module 3: the accumulator** (`softmax_online_acc`; your go).
  - Spec `ip/softmax/acc_spec.md`: ports, named latencies, the job rules, the O reader. Its §10 refinements of
    `architecture.md` §4.6:
    1. the $\alpha$ ring is in arrival order across runs and is not cleared at a run's end;
    2. the O reader starts after the run's last $O_8$ word, one row per $\lceil d/5 \rceil + 1$ cycles;
    3. the table credits keep v2's timing;
    4. `run_done` comes one cycle after the run's last row;
    5. one FIFO write enable per channel.

    `architecture.md` §4.6 and `simulator.md` §4.4 and the as-built note were updated to match.
  - Model `ip/softmax/acc_model.py` (`SoftmaxOnlineAcc`): the LOG and EXP groups (`XbarGroup`), the O reader (`Serial`),
    decisions by `ready`; processes blk and run. Case writer `acc_cases.py`, corpus generator `acc_gen_cases.py`, tests
    `test_acc_model.py` ALL PASS (`v3/work/f3/acc/logs/acc_model.log`):
    - GATE 1 on 290 cases (every stage == `attention_ref.ocarry_stage_values` / `epilogue`; every sent $O_8$ row);
    - fed v2's station inputs, every job event equals v2 `ocarry_cycle_model` on 35 schedules (decide, load_start,
      msb_fire, drains; `op_free` == `p_cr`, `la_free` == `la_cr`; the run end);
    - every event recomputed from spec §5, every readiness term and each input credit binding;
    - the 72 DSE instances inside the domain ($N_{EP} = 2d$, $N_{OC}$ by the floor rule);
    - values off and random order identical; mutants 16/16.
  - RTL, both twins `ip/softmax/rtl/{sim,vtr}/softmax_online_acc.v`, from v2's `att_ocarry_top.v`. The groups,
    engines, slot memories and FIFOs are unchanged. New: the E6 / E7 stream inputs into the $\alpha$ ring and the $\log l$
    table, the credits, the O reader, `run_done`. Twin gate ALL PASS (baseline `tools/twin_baseline/softmax_online_acc.diff`:
    7 hunks, weight path only, as v2's); lint 0 products.
  - Testbench `ip/softmax/tb/tb_softmax_online_acc.v` (R8 preload; replays the sources; checks the $O_8$ words,
    `run_done` cycles, credits before units, the probes) and runner `ip/softmax/tb/run_acc_rtl.py`.
  - Bring-up on 64×64 (`v3/work/f3/acc/bringup_rtl1`): **5/5 PASS** on the first run, every event and the total cycles
    equal to the model.
  - VTR smoke (`v3/vtr/smoke.py --module acc --point bert_tiny_128`; 128×128, seed 11; S 128, D 64, NBLK 8, SO = LN = 7,
    `P_CH` 8, $N_{OC}$ = 6):

    | `dpe` at elab / expected | `wc` placed / expected | Fmax (MHz) | CLB | memory | DSP | wall |
    |---|---|---|---|---|---|---|
    | 12 / 12 | 12 / 12 | 103.3 | 805 | 58 | 0 | 95 s |

    - 26 inferred memories, legal shapes: 8 FIFOs (512 × 65, 1R1W), 6 × lo_mem and e_mem (352 × 40, 1R1W), 6 × so_mem
      (352 × 5, 2R1W).
    - Path #1, 9.71 ns: register → NOT → 3-bit adder → 5 LUT levels → NOT → adder → NOT → subtractor → LUT → register.
      88 of the 100 worst paths start at that register, 12 at a second one (slack −9.68 … −9.15 ns).
    - Inferred from the path's shape, not mapped by name: the LOG engine's decision in one cycle, from the FIFO
      selection `(gf + P_CH − lbase) mod P_CH` and its compares, through `fifo_ok` and `decide`, into the same-cycle pop
      `(gf + P_CH − base_rd) mod P_CH < nact_rd`, to a FIFO pointer. This is v2 logic, unchanged here.
  - Corpus: `acc_gen_cases.py` wrote 19 GATE-1-certified cases to `v3/work/corpus/acc_64x64`.
  - **Fmax fix** (you: fix the Fmax first, then GATE 2). RTL only, both twins, no cycle changed (spec §10 item 6):
    - the FIFO sets of the LOG jobs became registered one-hot vectors (`nb1`, `rb1`, `cb1`, `need_l`, `need_r`) rotated
      by $N_{OC}$ per wave. They replace the base registers, the two `(gf + P_CH − base) mod P_CH` subtractions with
      their compares, and the compute stage's `(cbase + gi) mod P_CH` priority select (now an AND-OR select);
    - the LOG feed's adders are $\max(9 + SO, VWP) + 1$ = 17 bits at the smoke point (v2: 34).

    Twin gate ALL PASS with the baseline unchanged; lint 0; bring-up 5/5 again with every event and cycle equal
    (`v3/work/f3/acc/bringup_rtl2`). VTR smoke, same point and seed (run 1 kept in `v3/work/f3/acc/vtr_run1`):

    | run | `wc` | Fmax (MHz) | CLB | memory | DSP | wall |
    |---|---|---|---|---|---|---|
    | 1 (as written) | 12 / 12 | 103.3 | 805 | 58 | 0 | 95 s |
    | 2 (one-hot FIFO sets) | 12 / 12 | **156.3** | 754 | 58 | 0 | 77 s |

    Run 2's worst paths (`v3/work/f3/acc/vtr_run2`), 6.42 … 6.12 ns: 52 of 100 start at one register (adder → 6 LUT
    levels → adder → LUT → register), 48 at another (5 LUT levels → a slot memory's read address). Not mapped by name.
    The accumulator is now above the DIMM (132.3 / 140.6) and the softmax (140.3).
  - GATE 2 on the corpus, on the fixed RTL (your approval): **19/19 PASS** in 31 s, 8 jobs
    (`v3/work/f3/acc/gate2_run1/`, summary `v3/work/f3/acc/logs/gate2_run1.out`). Every case: 0 testbench errors
    ($O_8$ words, `run_done` at the model's cycle, no gap inside a row, credits granted before every unit, the FIFO /
    e_mem / reader probes, word and credit counts), every event line equal to the model's (69–2,082 events per case),
    total cycles equal. `SoftmaxOnlineAcc.BASIS` = "rtl-pinned"; the model suite re-run ALL PASS
    (`v3/work/f3/acc/logs/acc_model_final.log`).
- 2026-10-14: **F4, the layer** (`att_ctrl` + `att_layer`; your go). Logs in `v3/work/f4/logs/`.
  - Spec `top/spec.md`: the netlist (every wire), `att_ctrl`'s rules and latencies (`RUN_LAT`, `CR_LAT`, `DONE_LAT`,
    `BUSY_LAT`, 1 each), the model. Its §10 refinements of `architecture.md` §4.7 (updated): `x_rdy` waits for the
    copy's burst to end (a `dpe` keeps `MSB_SA_Ready` high through its load); `att_ctrl` reads `x_v`; jobs and runs
    offered from the start; one start per reset.
  - **Engine** (`sim/core/engine.py`; `simulator.md` §3.2, §4.5): data edges with fan-out and channel placement, a
    `pulse` port kind, credit edges (a credit can go to a controller instead of the producer). Existing graphs run
    unchanged: core tests ALL PASS (new: a hand-computed fan graph and 9 error cases), and the DIMM, softmax and
    accumulator corpora regenerate byte for byte. The accumulator's `run_done` became a pulse port (open in its own
    graph, so its events are unchanged).
  - Model: `top/model.py` (`AttCtrl`), `sim/workloads/attention_head.py` (`layer_params`, `attention_head`), case
    writer `top/cases.py`, tests `top/test_model.py` ALL PASS:
    - GATE 1 on 14 layers: O8 and every stream inside (L_Q, L_K^T, L_V in the DIMMs' memories, every score tile,
      every run's log P, every o_part tile) == `head_stages`; non-trivial values (BERT-Tiny's shape: 7,787 of 8,192
      O8 values nonzero, 89 distinct), 0.36 s per such layer;
    - every `att_ctrl` event recomputed from spec §5; admission terms bound: GEMM ready 222, PV B staging 248, QK A
      staging 56 (QK B never: its 2 matrices of $B_{kv}$ rows always have room);
    - the 432 DSE builds inside every module's guard; values off and random order identical; mutants 6/6.
  - RTL: `top/rtl/{sim,vtr}/att_layer.v` (wiring only; twin baseline: the 6 weight tie-offs) and `att_ctrl.v`
    (counters only; the same file in both twins). Twin gate ALL PASS (8 pairs; the whole layer elaborates in both
    twins); lint 0 products.
  - **Found at the first bring-up:** `gemm_top`'s `reg_full` is a busy flag one cycle behind the words, not the word
    valid (`architecture.md` §4.3 had it wrong); the word valid is the internal `out_valid` the v2 testbench read by
    name and the GEMM model was pinned to. All 5 cases failed on it (every DIMM operand shifted by one word). Fix:
    `out_valid` made a `gemm_top` output port (both twins; no logic changed; the GEMM's own testbench still passes,
    delta 0); `att_layer` takes it. `gemm_top.v` moved to FORKED in `tools/copies.py`.
  - Testbench `top/tb/tb_att_layer.v` (R8 preload of every crossbar; general window and credit monitors log every
    edge of the netlist by the stream rule) and runner `top/tb/run_layer_rtl.py`. Bring-up on 64×64
    (`v3/work/f4/bringup_rtl2`): **5/5 PASS**, every event of every edge (431–3,121 per case), the total cycles, the
    O8 values and `done` equal to the model.
  - Model-only finding (Needs you 13): the PV B staging (2 rows per copy) throttles the X stream on short GEMM
    periods (`v3/work/f4/exp/pb_cap.py`, `v3/work/f4/logs/exp_pb_cap.log`).
  - Gate-L corpus: `top/gen_cases.py --preset corpus` wrote 13 GATE-1-certified layers to
    `v3/work/corpus/layer_64x64`.
  - Forked from v2: both RTL twins, the testbench, the twin baseline. Obsolete (`tools/cleanup_f3.sh`): the two
    `att_ocarry_top.v` copies, `tb_att_ocarry_top.v`, `gen_ocarry_cases.py`, `run_ocarry_rtl.py`,
    `twin_baseline/att_ocarry.diff`; the `att_ocarry` twin pair is replaced by `softmax_online_acc`. Copy gate 52/52 OK +
    22 forked.
- 2026-10-15 (model only, answering the user's questions on Needs you 12–13): the PV B credit loop measured per token
  (`v3/work/f4/exp/pb_loop.py`): loop = GEMM part + PV B part = 25 + 40 at BERT-Tiny 64×64, 37 + 40 at 128×128, 24 +
  28 at JetFormer-150P 128×64; the credit binds when the loop exceeds 2 GEMM row periods. `pb_regs.py` (10 layers)
  and `pb_dse_regs.py` (432 DSE builds): 4 credits per copy == no credit, at most one row per channel in the row
  registers. `pb_dse.py`: 176/432 builds faster with 4 credits, max 8.9 %, none slower.
- 2026-10-15 F4 close (your go):
  - VTR smoke of the head (`v3/vtr/smoke.py`, then `--module layer`, BERT-Tiny at 128×128, P_PROJ 1, seed 11;
    `v3/work/vtr/att_layer_bert_tiny_128/`, log `v3/work/f4/logs/vtr_smoke_layer.out`): PASS. Elaboration 278 / 278
    `dpe`, 70 memories, 0 Parmys-illegal shapes; VPR wc 278 (expected 278), **116.547 MHz**, CLB 15,837, memory 376,
    DSP 0, io 88, wirelength 3.94 M; 12,306.6 s (ABC most of it). Path #1: 8.57 ns = clock-to-Q + 2 LUTs (0.36 ns)
    + 8.16 ns of wire, a register to the read address of a 64 × 128 dual-port memory (the QK DIMM's B memory, the
    only 64-deep one). The run used the 2-credit `att_ctrl`; the 4-credit change is one compare constant.
  - PV B credit 4 rows per copy (`att_ctrl.v` both twins, `top/model.py` `PB_CAP`, `top/test_model.py`, the DIMM
    model's `CAP_B`), then the order rule (the DIMM model's B port raises on rows out of row order; tests in
    `ip/dimm/test_model.py` staging and `top/test_model.py` rules; spec text in `top/spec.md` §3/§5/§10,
    `ip/dimm/spec.md` §3/§5/§10, `architecture.md` E0/E3/§5.2). The order is needed: P_PROJ 2 with copy 1 starved
    overran the row registers at 4 credits (`v3/work/f4/exp/pb_skew.py`); the user chose the rule over 4 registers.
    Gates: head model ALL PASS, DIMM model ALL PASS, DIMM corpus regenerates byte-identically, all 432 DSE builds
    run clean.
  - Rename "layer" → "head": new `top/rtl/{sim,vtr}/att_head.v` (VTR twin from `v3/work/f4/make_top_vtr.py`; equal
    to the old twin apart from the name), `top/tb/tb_att_head.v`, `top/tb/run_head_rtl.py`,
    `tools/twin_baseline/att_head.diff` (equal to the old baseline apart from the name), `head_params`, smoke
    `--module head`, gate H; docs where "layer" meant the head. Gates: check_twins ALL PASS (+ self-test), lint 0
    products, copies 50/50 OK + 24 forked, head / DIMM / core models ALL PASS.
  - Softmax R ≠ C (`ip/softmax/gen_cases.py --preset rc`; the softmax corpus regenerates byte-identically):
    `sm_rc_128x64` 1/1 PASS (1,462 events, 4,421 cycles, values; `v3/work/f4/softmax_rc_run1`).
  - Bring-up again on the final RTL (4 credits, new names; `v3/work/f4/bringup_h`, `v3/work/f4/bringup_rtl3`):
    **5/5 PASS**, every event (428–3,121 per case), the total cycles (933–7,049) and the values equal the model's.
  - Gate H (`v3/work/corpus/head_64x64`, `v3/work/f4/gateH_run1`, log `v3/work/f4/logs/gateH_run1.out`): **6/6 PASS**:
    every event (431–4,017 per case), the total cycles (1,100–8,109) and the O8 values equal the model's; X later
    than `x_rdy`, slow X, a late start, $N_E = d$, $V = 3$, $d = 64$ (`H_n128_d64`: 285 crossbars, 41 min). With the
    bring-up 5/5 and the softmax R ≠ C 1/1, **F4 is closed**; `AttCtrl.BASIS` = rtl-pinned; head / core models ALL
    PASS after the change.
  - The mapping discussion (your request, model only): $N_{EP} = d$ against the guards and in cycles
    (`v3/work/f4/exp/nep_{sweep,cap}.py`, logs `nep_*.out`; Needs you 2); $N_E$ and $P_{proj}$ ratios at 4 credits
    ($N_E = d$ ×1.005–1.17 cycles; $P_{proj}$ 2 ×0.59–0.92, 4 ×0.39–0.91); the VTR stage times of the head smoke
    (Needs you 16).
- 2026-10-15 Fmax fix 1 (your request "fix the frequency", after the architecture page): the head smoke's 100
  reported paths were one class, the QK DIMM's B memory read address (8.47–8.57 ns, 0.4 ns of logic): `go_q` (the
  job start) crossed the chip to the 8 slices and selected the first read address through `take_start` muxes.
  `dimm_tile_top.v` (both twins): each slice loads its A / B slot from the job register `ja_q` / `jb_q` while idle
  (`ga_q` / `gb_q` removed; `ja_q` / `jb_q` reset), the wave count `ns_q` and the fill index `fi_q` are zero while
  idle, so `ra` and `a_ra` come from slice registers only. Every read address in a job's cycles is unchanged (no
  timing-rule change; `ip/dimm/spec.md` §10 item 7). Twin gate ALL PASS, lint 0; a 4-case DIMM check
  (`v3/work/f4/fmax_check_rtl1`: two slices and channels with slot changes, a starved job, PV over 2 runs, 8 slices)
  4/4 PASS (every event, cycles, values, memory images). Running: VTR smokes of the head
  (`v3/work/vtr/att_head_bert_tiny_128`) and of the QK DIMM alone (its F3 summary saved in
  `v3/work/vtr/dimm_tile_top_qk_bert_tiny_128_f3`; F3 path #1 was a different class: a crossbar's `MSB_SA_Ready`
  → 3 LUTs → an engine register, 7.58 ns, 6.9 ns of it wire). Afterwards (your approval): the DIMM GATE 2 corpus and
  the head bring-up on the changed RTL.
  - QK DIMM VTR smoke on the fix-1 RTL (`v3/work/vtr/dimm_tile_top_qk_bert_tiny_128`, 4,638 s): 130/130 `dpe`,
    **130.643 MHz** (F3: 132.342), CLB 9,004 (8,991), memory 88: no change, as expected (the address path was not
    the DIMM's own limit). Its top 100 paths form a wall of classes at 6.7–7.7 ns: the leader's `MSB_SA_Ready` →
    3 LUTs → the other crossbars' `w_buf_en` (7.68 ns, 12 paths; the take-now feed strobe), a comparator register
    path (7.49), the leader's ready → engine registers (7.30), and counter → adders → 4 LUTs → register paths
    (7.13 and below, ~80 paths). Beyond ~130 MHz needs work on several of these classes inside the slice.
- 2026-10-15 mapping (your decisions after reading the architecture page): the latency terms on the 72 rows
  (`v3/work/f4/exp/latency_terms.py`, log `latency_terms.out`): front = $S T_p / P_{proj}$ + 80–140, core = $R_b B$
  blocks at the score stream $\lceil S B_{kv}/5 \rceil$ (median period 1.02× the stage estimate), tail = the last
  accumulator jobs and the O read-out. One at a time around the chosen point (`nexp_ne_72.out`): $P_{proj}$ 1 / 2
  +41–48 % / +11–16 %; $N_E = d$ ×1.011–1.169 (72/72 inside); $N_{EXP} = 4$ −6 % median but outside on 20 rows;
  $B_{kv}$ 8 / 32 0 to +8 %; $X_S$ 8 / 32 ±1.5 %. Compute cycles at the chosen mapping (`compute_cycles_72.out`): the
  final O read-out is 3.0–21.7 % of the full cycles (median 11.0 %); e.g. BERT-Tiny 128×128 8,684 → 6,889 cycles,
  232 crossbars. `experiment.md` §4–§7 and `architecture.md` §1 / §10 rewritten to the fixed mapping.
- 2026-10-15 **O read-out out of the cycles** (your request: the read-out is set by the 40-bit port, not by the
  crossbar size or the mapping; `acc_spec.md` §10 item 7):
  - RTL, both accumulator twins: the epilogue's $O_8$ goes to its own memory `o8_mem` per crossbar
    ($W \cdot 2^{\lceil \log_2 LW \rceil}$ × 40 bits), and the O reader reads it on its own port while the next run
    computes. `e_mem` keeps only the rescale's $e$ (its read-address mux and write-data mux are gone). The read-out
    hold `o_ok` now gates only the next run's epilogue. `run_done` pulses one cycle after the run's end (`o8_last`),
    so the head's `done` = the last run's $t_{o8} + 2$. Probe `emem_err` → `omem_err` (an $O_8$ write while the
    reader reads). `att_ctrl` and `att_head` are unchanged.
  - Model: `acc_model.py` (the rescale no longer waits for $t_{free}$; `run_done` at $t_{o8} + 1$; memories
    $3 N_{OC}$). `test_acc_model.py`: rules (`epilogue.free` binds 4×, `rescale.free` gone); the closed form vs v2
    with v2's O-feed hold off (77 of 105 runs compared, 14 schedules stop at an epilogue held by the read-out, a rule
    v2 does not have); a mutant case where the hold binds. `top/test_model.py`: `done` before the read-out. Specs:
    `acc_spec.md` §2–§7, §10; `architecture.md` §4.6, §4.7, §9, §10; `experiment.md` §5; `top/spec.md` §5.
  - Gates: twins ALL PASS, lint 0, copies 50/50 + 24 forked; accumulator model ALL PASS (GATE 1 290, mutants
    16/16); head model ALL PASS (432 builds inside the guards, mutants 6/6).
  - Accumulator VTR smoke (128×128, seed 11; the F3 result kept in `v3/work/vtr/softmax_online_acc_bert_tiny_128_f3`):
    12/12 crossbars, **152.4 MHz** (F3 156.3), CLB 726 (754), memory 70 (58: the 6 `o8_mem` take 12 blocks), DSP 0,
    88 s. Path #1 6.55 ns: LUT levels into a slot memory's read address, the F3 class.
  - RTL at 64×64 (small): the accumulator bring-up 5/5 + `acc_noc1_b1` 1/1 (the reader overlaps the next run in 5
    cases; the epilogue hold binds in 2, on 8 and 4 jobs; `v3/work/f4/omem/acc_rtl1`, `acc_rtl1_hold`); the head
    bring-up 5/5 (`v3/work/f4/omem/head_rtl1`, 272 s). Every event, the cycles, `run_done` / `done` and every $O_8$
    value equal the model's. The head runs also carry the fix-1 DIMM.
  - The 72 builds (model; `v3/work/f4/exp/compute_cycles.py`, `logs/cc72_{before,after}.tsv`, `omem_hold72.log`):
    the 42 builds with $R_b = 1$ are unchanged ($T = t_{o8} + 2$, one cycle more than the first rule's $t_{o8} + 1$);
    the 30 with $R_b \ge 2$ end 0–3.0 % earlier (median 1.6 %), because the earlier read-outs no longer hold the
    next run. The epilogue hold never binds in the 72 builds (smallest margin 1,743 cycles). E.g. BERT-Tiny 128×128
    $T$ = 6,890 (8,684 with the final read-out); ViT-B/16 128×128 21,745 → 21,101.
- 2026-10-15 **No O reader** (you, after asking why the `o8_mem` version used more memory: "remove the O reader and
  just expose the final accumulated results as output of the top module, the O projection will consume it"):
  - RTL, both twins: `softmax_online_acc.v` loses the O reader, `o8_mem` and the read-out wait (`o_ok`); E9 is
    `o_v` (1 bit, high while the normalize jobs drain) and `o_d` ($N_{OC}$ × 40 bits; word $i$ = crossbar $i$'s
    $O_8$ word, registered two cycles after the drain; zeros on crossbars without a window in the last wave);
    `run_done` one cycle after the run's last $O_8$ word. `att_head.v`: `o_d` widens to $N_{OC}$ × 40 bits.
    `att_ctrl` unchanged. Twins ALL PASS (both elaborate), lint 0.
  - Model: `acc_model.py` (E9 = one window per normalize wave, `E9_LAT` = 2, `e9_rows` decodes it to the $O_8$
    rows; no reader; memories $2 N_{OC}$; no $O_8$ memory write, no reader reads), the case writers (GATE 1 on the
    decoded E9; `o_win.txt`), the head workload's sink. Accumulator model ALL PASS (GATE 1 290, closed form 35
    schedules == v2 on every run, mutants 14/14); head model ALL PASS. The 72 builds: $T$ equal on 72/72 to the
    `o8_mem` version (`logs/cc72_noreader.tsv`), e.g. BERT-Tiny 128×128 $T$ = 6,890.
  - No RTL simulation (you). Head VTR smoke on this RTL (fix-1 DIMM included), BERT-Tiny 128×128, P_PROJ 1, seed 11,
    `clock.sdc` (clock only, no I/O delays: I/O paths are not timed), in `v3/work/vtr/att_head_bert_tiny_128_o8out`
    (`smoke.py --tag`, beside the fix-1 smoke still running). Elaboration: 278 `dpe` (expected 278), the same 70
    inferred memories (749,376 bits) as the fix-1 circuit with the old accumulator; `o_d` is 240 output pins.
- 2026-10-15 Fmax fix 1, head smoke result (`v3/work/vtr/att_head_bert_tiny_128`, BERT-Tiny 128×128, P_PROJ 1,
  seed 11, `clock.sdc` read by VPR; this circuit predates the O-reader removal): 278/278 `dpe`, **129.625 MHz**
  (F4: 116.547, +11.2 %), CLB 15,891 (15,837), memory 376 (376), DSP 0, io 88, 4.0 h. Path #1 7.74 ns: register →
  3 LUTs → a subtractor → register, about 88 % wire. The top 100 paths (7.74–6.84 ns) are mixed: 51 register →
  register, 32 into a crossbar's `w_buf_en` (the DIMM's take-now feed strobe, its own limit alone at 7.68 ns), 17
  others. The head now sits at the QK DIMM's own limit (130.6 MHz alone); going higher means the multi-class slice
  work (Needs you 15).
- 2026-10-15 head VTR smoke on the final RTL (no O reader, `o_d` 240 bits; fix-1 DIMM), BERT-Tiny 128×128, P_PROJ 1,
  seed 11, `clock.sdc` read by VPR (`v3/work/vtr/att_head_bert_tiny_128_o8out`, 4.0 h): 278/278 `dpe`, CLB 15,804
  (15,891 with the O reader), memory 376 (376), DSP 0, io 288 (88: `o_d` 40 → 240 bits), **116.387 MHz** (129.625 on
  the fix-1 circuit with the O reader). Resources as expected. Path #1 8.62 ns is DIMM logic, not the accumulator: a
  crossbar's `MSB_SA_Ready` → 5 LUTs → a subtractor → register, about 87 % wire; the top 100 paths (8.62–7.17 ns): 45
  register → register through an adder, 33 `MSB_SA_Ready` → register, 17 into `w_buf_en`. The logic on the path did not
  change, so the gap is placement: one seed cannot tell seed noise from an effect of the 200 extra output pins
  (wirelength-driven placement still pulls logic toward them; timing excludes I/O). Proposed (your go): VPR only, seeds
  13 and 17, on both synthesized netlists (about 30 min, 4 runs in parallel).
- 2026-10-15 **The DSE's model rows** at the fixed mapping $P_{proj} = 1$, $N_E = N_{EP} = 2d$ (your decision):
  - `tools/check_head_params.py` (new, static): for all 72 builds it evaluates `top/rtl/vtr/att_head.v` (localparams,
    the 8 instances, each module's header defaults) and compares with the simulator's module models: every parameter
    equal, crossbars RTL == `head_params` == the module models' resources. ALL PASS; a negative control (two corrupted
    model parameters) gives 144 mismatches.
  - Energy counts fixed to v2's attention ledger: the DIMM's pairing adds (one per product, `ip/dimm/model.py`) and
    narrowing compares (one per QK output) were missing; FIFO words now count as memory bytes, written once and read
    once (softmax: 5 bytes per word; accumulator: 9). Selects stay unpriced, as in v2. Specs: `ip/dimm/spec.md` §7,
    `ip/softmax/spec.md` §7, `acc_spec.md` §7, `simulator.md` §4.7, `experiment.md` §5. Gates: DIMM, softmax,
    accumulator and head models ALL PASS; F2 (the 48 FC rows) ALL PASS.
  - `dse/att_rows.py` (new) -> `work/dse/att_model_72.csv`: T, energy per term and per module, setup energy,
    crossbars, crossbar area, the model's memory bits; the smoke point also its VTR area and latency. BERT-Tiny 128×128:
    T 9,405 cycles, 933.6 nJ (setup 45.1 nJ apart), 278 crossbars (= VTR), area 43.92 mm² (CLB 15,804, memory 376,
    crossbars from VTR), 80.8 µs at 116.4 MHz (seed 11). Over the 72 rows the energy is 61.0 % crossbar passes, 9.8 %
    their port traffic, 27.9 % adds, 0.7 % compares, 0.5 % memory; by module QK 46.3 %, PV 45.3 %, accumulator 5.2 %,
    GEMMs 1.9 %, softmax 1.3 %. The GEMMs still count their output bytes as written (as in FC), which double-counts
    3 n d bytes in the head (BERT-Tiny: 0.24 nJ, below 0.03 %).
  - CLB, memory blocks and Fmax of the other 71 builds need VTR (Needs you 16).
- 2026-10-15 **Memory blocks: traced and predicted** (your question: is the memory count valid, can the simulator
  predict it):
  - VPR's packed netlist of the head smoke (`att_head_bert_tiny_128_o8out`): all 376 blocks in the arch's 20 Kb block
    in its 1024 × 20 dual-port mode, holding exactly the 70 memories Yosys inferred (nothing added, nothing lost). Each
    memory takes ⌈bits / 20⌉ blocks (1, 2, 4, 7 or 26), which sums to 380; the accumulator's six 5-bit sign memories
    (one per crossbar, same addresses and write enable) share 2 blocks instead of 6: 376. The DIMM's banks in a slice
    share addresses but not write enables, so they do not pack.
  - The simulator's memory inventory equals the RTL's 70 memories at that point (every shape and count). New:
    `Resources.mem_shared` (the accumulator's lock-step groups), `area.mem_modes / mem_blocks / predicted_mem_blocks`
    (the dual-port modes read from the arch XML), and `dse/att_rows.py` columns `mem_blocks_model`,
    `area_mem_model_mwta`, `mem_max_words`, `mem_check`. Prediction at the smoke point: 376 = VPR. The 72 builds:
    73–392 blocks; the deepest memory is 1024 words, inside the 1024 × 20 mode. Gates ALL PASS.
  - For the DSE: per build, Yosys's memory list must equal the simulator's before the long run, and VPR's memory and
    crossbar counts must equal the prediction after it. CLB is the only area term the simulator cannot predict.
- 2026-10-15 **F5 VTR driver `vtr/vtr_dse.py` and its test** (you: "proceed, report to me after the driver test
  finished"):
  - The driver: the 72 builds at the fixed mapping; circuit = the smoke's (`smoke.circuit` gained a `params`
    argument, `smoke.elab` a runner hook; the smoke's own circuit is unchanged, byte-identical to the final head
    smoke's file); folder `work/vtr/dse/<build>_<hash12>/`; elaboration check, one synthesis (`-end abc`), VPR per seed
    (the full flow's VPR command line under `time -v`), checks per seed, `work/dse/vtr_att_72.csv`, run log
    `work/dse/vtr_dse.log`; memory gate (per-process reserves in a budget), `prlimit` 48 GiB, no timeout; resume by
    step. `--self-test` (fake Yosys, flow and VPR) ALL PASS; 6 of 6 injected bugs caught. `dse/att_rows.py --vtr`
    reads the CSV and adds EDAP (pJ × ns × mm²).
  - Elaboration of the 72 (36 at once, 3.5 min, Yosys peaks 0.41–0.84 GiB): crossbars equal on all 72; 37 passed at
    first. The memory lists found two bugs in the DIMM model's memory list (`ip/dimm/model.py`): the A and B bank
    memories of one shape were counted once (an assignment, QK at $I = 256$), and depths were not rounded to the
    RTL's address fields (at least 1 bit per field; $T_W = 1$). Fixed; regression test `test_memories` in
    `ip/dimm/test_model.py` (values from Yosys; the old formula fails 4 of its 8 instances); DIMM gate ALL PASS,
    `check_head_params` ALL PASS. The 18 builds at $I = 256$ now predict 14–56 more memory blocks (range 75–412;
    `work/dse/att_model_72.csv` regenerated; cycles, energy and crossbars unchanged). The driver now caches Yosys's
    result and recomputes the check every run: 51 / 72 pass with no Yosys rerun. The other 21 are the $V > 1$ builds,
    three extra memories each, `gemm_top`'s `tree` (Needs you 18).
  - JetFormer-150P 128×128 end to end: synthesis 3,218 s (Parmys 64 s at 1.52 GiB, ABC 52 min at 0.5 GiB); VPR
    seeds 11 / 13 / 17 in parallel, 432–437 s each at 4.26 GiB: 132.3 / 136.5 / 147.2 MHz, mean 138.7 MHz; CLB 8,038;
    memory 151 = predicted 151; crossbars 146 = 146; I/O 208; DSP 0. Priced from the CSV: 1,346 cycles, 34.86 nJ,
    9.71 µs, 22.27 mm², EDAP 7.53e9.
  - The same command again: no tool started, every step skipped, the CSV line byte-identical.
  - Time: ABC grows about with the square of the netlist size (43 runs of v2 and v3; v3's heads take about twice
    v2's attention at equal size); this build took 52 min against 61 min scaled from the head smoke. The full run's
    critical path is the largest build's ABC: about 11–16 h if the $I = 256$ netlists are about 1.6× the smoke's, as
    in v2 [estimate]; the whole run about 12–17 h wall (was 10–14 h) and about 350 CPU-hours.
- 2026-10-15 **The $V > 1$ reduction tree fixed** (you: "fix the tree, run the 64x64 head check"):
  - RTL, both `gemm_top` twins identically: `tree` is one wide register (stage $s$, slot $k$ at bits
    $32(s \cdot NSLOT + k)$, stage 0 unused so no index goes negative), each index a function of the loop counters only
    (the per-iteration `g` variable removed); the read-out `red` reads the last stage's slices. Only the $V > 1$ branch
    and the read-out changed. Gates: `check_twins` ALL PASS (the twin diff unchanged), `lint_rtl` 0 runtime products
    (the 2 reported in `gemm_top` are v2's serializer `s_idx * EPS`, unchanged), `copies` 50 / 50 (gemm_top a fork
    since F4).
  - Testbench `tb_att_head.v` takes the E9 windows (`o_win.txt`, `o_d` $N_{OC}$ × 40 bits, the window monitor with
    LW words and W waves per run, `+NOWIN` from the case writer); `top/cases.py` writes `NOWIN`.
  - The 64×64 head check, gate H's $V = 3$ head `H_v3_p2` (n 32, $d_m$ 192, d 16, P_PROJ 2; the corpus's stimulus,
    regenerated in `work/f5/head_v3`, GATE 1 passed): **PASS**, 466 / 466 events equal the model's, 937 cycles = the
    model's, testbench errors 0 (52 O words = 4 windows × 13 with the oracle's values, done at the model's cycle);
    23 s (`work/f5/head_v3_rtl`). It is also the first RTL run of the E9 output since the O-reader removal.
  - The elaboration check of the 72 builds on the fixed RTL (new circuit hashes, new folders): **72 / 72 OK**, no
    `tree` memory left, the 21 $V > 1$ builds' memory lists equal the simulator's; 3 min 15 s, Yosys peaks
    0.38–0.84 GiB. The folders of the earlier circuit (the first elaboration and the JetFormer test, whose result
    138.7 MHz stays in its folder) are no longer used; the JetFormer build runs again in the launch.
- 2026-10-15 20:30 **F5 VTR launch** (you: "launch the full DSE. and spawn the background watcher, report every 90 mins"):
  `vtr/vtr_dse.py` on all 72 builds, seeds 11 / 13 / 17, 36 workers, the memory gate (budget 99 GiB), 48 GiB per
  process, no timeout. Driver pid 4190865 (its own session: it survives this Claude session; `work/dse/vtr_dse.pid`),
  stdout `work/dse/vtr_dse_full.out`, every event `work/dse/vtr_dse.log`, results `work/dse/vtr_att_72.csv`.
  Watcher `vtr/dse_watch.py` (pid 4191428; self-test ALL PASS): a status report 2 min after its start, then every
  90 min, and a final one with every build when the driver exits, appended to `work/dse/vtr_dse_status.log`.
  The 72 elaborations were reused (72 / 72 OK); syntheses start largest first, 60 s apart. Estimate: 12–17 h wall.
  To stop: kill the driver by its pid, then its tools (their pids are in the run log). To resume: the same command.
- 2026-10-16 10:30 **DSE status** (13 h 50 min in): 21 / 72 builds complete, 39 syntheses, 96 / 216 VPR seeds; no
  crash, crossbars equal on every seed. Synthesis under the 36-way load: 3.3–5.3 h at $I = 64$, 7.2–8.5 h at
  $I = 128$, 11.5–13.5 h at $I = 256$. Memory blocks equal the prediction on every seed at $I = 128$ (58) and $I = 256$
  (17); at $I = 64$ VPR places 5–7 more than predicted (397–399 vs 392, the same on every seed of a build), so those
  21 seeds are "not counted" by the strict check (their VPR numbers are in the folders and the CSV). The memory gate
  (12 GiB per VPR) holds the last 32 syntheses behind the VPR queue for about an hour. **You: no fix needed (neither
  the prediction nor the gate); wait for the run.**
- 2026-10-16 15:31 **F5 VTR done** (19 h 00 min after the launch): 72 / 72 syntheses, 216 / 216 VPR seeds, 0 tool
  failures, 0 driver errors; crossbars equal on every seed. Memory blocks equal the prediction on 56 builds; on the
  16 builds of the four $d = 64$ shapes at $C = 64$ VPR places 5–8 more (397–400 vs 392, the same on every seed), so
  the strict check counts none of their seeds (the driver's exit 1); their VPR numbers are in the CSV and folders.
  Fmax, mean of 3 seeds: 93.1–147.6 MHz, median 122.3; seed spread median 12.2 MHz, max 35.3. Syntheses: median
  3 h 56 min, max 13 h 28 min (the $I = 256$ builds 11.5–13.5 h under the 36-way load); VPR: median 20 min, max
  50 min. Run folders 296 GB (0.96 TB free). Results `work/dse/vtr_att_72.csv`; the final report (every build) at the
  end of `work/dse/vtr_dse_status.log`. Next, on your go: pricing (`dse/att_rows.py --vtr`; whether the 16 builds are
  priced from VPR's own memory count), then the figures (geomean ranking, Pareto front).
- 2026-10-16 **Pricing and figures** (you: "go with pricing and figures"; the 16 builds priced from VPR's count):
  - `vtr/vtr_dse.py`: a seed counts when VPR ended OK, Fmax > 0 and the crossbars are equal; the memory blocks vs the
    prediction go to a new column `mem_check` (self-test ALL PASS); `--aggregate` rebuilt the CSV from the folders
    (no tool): 72 / 72 builds counted, 3 seeds each; `mem_check` equal on 56, "VPR 397–400 vs predicted 392" on the 16
    builds of the $d = 64$ shapes at $C = 64$; the 56 others unchanged.
  - Pricing: `dse/att_rows.py --vtr work/dse/vtr_att_72.csv` -> `work/dse/att_priced_72.csv` (each seed's Fmax kept):
    latency 8.8–626 µs, area 10.9–76.6 mm², energy 34 nJ–8.3 µJ, EDAP 5.5e9–2.8e14 pJ·ns·mm².
  - Ranking: `dse/rank.py` (ported from v2's `rank_dse.py`, forked in `tools/copies.py`; self-test 21 checks ALL
    PASS): FC from the 48 snapshot rows rebuilt by the v3 model, each seed's Fmax re-read from v2's VPR folders —
    reproduces v2's FC ranking (largest relative difference 3.7e-16). **Attention: 128×64 is the best on all six
    workloads** (G 1.000 [0.994, 1.000], first in 100 % of 2,000 seed resamples; factors E ×1.03, D ×1.05, A ×1.00),
    then 256×64 0.753, 128×128 0.689, 256×128 0.574, ... 1024×256 0.150. **FC: 512×128** (G 0.829, first in 100 %),
    then 256×128 0.622, 512×256 0.619.
  - Figures (`dse/plot_dse.py`, miniconda Python; ported from v2's `plot_dse.py` and `plot_pareto_family.py`):
    `work/dse/figures/dse_{fc,attention}.{png,pdf}` (four panels) and `dse_pareto.{png,pdf}` (FC: front 128×64,
    256×64, 256×128, 512×128; attention: 128×64 alone on the 2-cost front, 128×128 also on the 3-cost front).
- 2026-10-16 Results page (you, for viewing in the Claude app): https://claude.ai/artifact/KiVh2rqfLT4ifXSiCMxbeR
  (private) — both ranking tables, the three figures with a zoom toggle; source `work/dse/figures/dse_results.html`
  (generated from the ranking JSONs), images published beside it.
- 2026-10-16 **FC × attention cross score** (you: the Pareto front with x = the FC EDAP score, y = the attention EDAP
  score; v2's metric, `v2/work/dse_v1/combined/plot_pareto.py`, recalled): `dse/plot_dse.py` -> 
  `work/dse/figures/dse_cross.{png,pdf}` (forked in `tools/copies.py`): one dot per config at (G_FC, G_ATT), the
  Pareto front (no config better in both) **128×64, 256×64, 256×128, 512×128**, v2's max-min pick **256×128** (both
  scores ≥ 0.574, the only config in that square), seed bands (5–95 %) as whiskers. v2's other rules on the same
  scores: geo √(G_FC × G_ATT) and the pooled 10-workload geomean pick 256×64 (0.626 / 0.650); the worst single
  workload picks 256×128 (0.436); best pair 128×64 (attention) + 512×128 (FC). Which rule is the headline: yours (the
  combined ranking is still deferred in `experiment.md` §5). Added to the results page (version 2).
- 2026-10-16 **Cross score in 1 − EDAP form** (you: "Let's do 1-EDAP. The point closer to the origin is the better"):
  `dse/rank.py` adds `cross_ranking` (self-test 24 checks ALL PASS; the family rankings byte-identical) ->
  `work/dse/ranking_cross.json`: d = distance of (1 − G_FC, 1 − G_ATT) from the origin, its seed band, and how often
  each config is the closest (draw i of the FC resamples with draw i of the attention ones). **Closest: 256×64,
  d = 0.539 (0.521–0.564), the closest in 99 % of the 2,000 draws**; then 256×128 0.569 (1 %), 512×128 0.641, 512×64
  0.704, 128×64 0.714; the front unchanged (128×64, 256×64, 256×128, 512×128). Figure `figures/dse_cross.{png,pdf}`
  redrawn (equal axes, distance arcs); results page version 3 with the distance table.
- 2026-10-16 **No resampling** (you: "dont use the 2000 points. just the raw data"): `dse/rank.py` rewritten without
  the seed draws (self-test 21 checks ALL PASS; every G, rank, factor and per-workload score identical to before; FC
  still equals v2); `dse/plot_dse.py` panel (c) = G only, the cross figure without whiskers; new `dse/results_page.py`
  regenerates the page from the three JSONs (results page version 4, no resampling text). Results unchanged:
  attention #1 128×64 (G 1.000), FC #1 512×128 (0.829), cross: 256×64 closest (d 0.539), then 256×128 (0.569).
- 2026-10-16 **Latency vs area** (you: "just latency vs. area ... each config has an area / latency score = current
  value / max value, so the lower the better"; my choices, stated: per-workload scores averaged by the geometric mean,
  the families combined by the geometric mean of their scores). `dse/rank.py` `la_scores` / `la_cross` (self-test 25
  checks ALL PASS) -> `work/dse/latency_area.json`; `dse/plot_dse.py` -> `figures/dse_la.{png,pdf}` (three panels)
  and `dse_la_{fc,attention,cross}.png`; `dse/results_page.py` -> results page version 5 (this view only).
  Fronts (area score / latency score): **FC** 512×128 (0.353 / 0.710), 256×128 (0.467 / 0.516), 256×64 (0.511 /
  0.489), 128×64 (0.740 / 0.354); **attention** 128×64 alone (0.449 / 0.522: smallest area and lowest latency);
  **across** 512×64 (0.460 / 0.703), 256×64 (0.483 / 0.537), 128×64 (0.577 / 0.430). 256×128 is not on the cross
  front: 256×64 is lower on both (0.483 / 0.537 against 0.529 / 0.571).
- 2026-10-16 **Cross-family on the area-delay product** (you: the equal-weight area / latency scores across
  families are wrong, since the families' fronts differ; use the ADP score, x = FC, y = attention): `dse/rank.py`
  `adp_scores` / `adp_cross` replace `la_cross` (self-test 26 checks ALL PASS); `latency_area.json` key `adp`.
  **Front: 256×128 (FC 0.404, attention 0.384), 256×64 (0.419, 0.272), 128×64 (0.439, 0.238)**; the FC ADP scores on
  the front lie within 9 % of each other, the attention ones within 38 %. Figure `figures/dse_adp_cross.png` (and
  panel (c) of `dse_la.{png,pdf}`); results page version 6.
- 2026-10-16 **Energy column and distance circles** (you): `dse/rank.py` adds the energy score (energy ÷ the highest
  energy per workload, geometric mean; beside the fronts, not part of them) and, on the ADP cross plane, the distance
  d = sqrt(FC ADP² + attention ADP²) with the rows sorted by d (self-test 26 checks ALL PASS). Figure
  `dse_adp_cross.png` / panel (c) of `dse_la.{png,pdf}`: axes from 0, circles of equal d, the solid one through the
  closest. **d: 128×64 0.499, 256×64 0.500 (0.13 % apart, a tie), 256×128 0.558**, then 512×64 0.635, 512×128 0.639.
  Energy scores: FC 128×64 0.848 / 256×64 0.489 / 256×128 0.424 (512×128 the lowest, 0.306); attention 0.470 /
  0.544 / 0.505. Results page version 7. Correction to my chat note: 128×64 uses 2.8× 512×128's FC energy (3.6× the
  best of each workload, not of 512×128).
- 2026-10-16 **Final results and the FC vs attention analysis** (you: update `experiment.md` and the LEDGER with
  the final results, and explain why attention differs from FC). `experiment.md` §8 (results) and §9 (analysis);
  `dse/breakdown.py` -> `work/dse/breakdown.json`. Findings:
  - Architecture: FC is a weight-stationary GEMV (1–64 tiles, a larger array holds more weights per tile);
    attention multiplies activations, so its crossbars are EXP / LOG converters on $I \times I$ windows, their count
    fixed by $d$ (78 / 146 / 278–297 for $d$ = 16 / 32 / 64) and nearly the same at every array size.
  - Area: FC 75–96 % crossbar tiles (8× the grid area for 32× the cells, so it falls with size); attention 65–86 %
    CLB (10.4k / 12.9k / 17.5k CLBs at $C$ = 64 / 128 / 256) plus tiles that grow with $R \times C$.
  - Latency: FC 52–172 cycles at 358–451 MHz; attention 12k–22k cycles at 110–131 MHz. Measured in the simulator:
    the attention projections end at $n(\lceil \min(d_m, R)/5 \rceil + 8)$ cycles (within 7 cycles on all 72),
    a median 50 % of the cycles (36–86 %), growing with $R$ only while $d_m > R$; the core is about $n^2/5$
    (the score port), independent of the array.
  - Energy: a pass costs the full array (14.8 to 103.4 pJ); FC passes fall 30 → 2 with size, so its energy falls
    with area; attention's pass count depends on $I$ only (62k / 31k / 16k), so at a fixed $I$ energy rises with $R$.
  - Assumptions that drive it (§9.6): the fixed mapping, the full-array pass price, one projection copy, the 40-bit
    ports, FC as one GEMV. Next: Needs you 19 (the simulator for sensitivity studies).
- 2026-10-17: **the simulator refactor** (your request: human-readable, camelCase, OOP, modular, same results; your
  decisions: one package `v3/simulator/`, about a third of the checks kept — the engine's wiring and protocol checks,
  the RTL domain guards, the port contracts — the RTL parameter and localparam names kept, the platform shrunk to
  NL-DPE's needs with functional equivalence as the bar, the agent implementing; "git tracking is good" → the
  pre-refactor tree committed as `816807b`).
  - Step 0: the reference frozen from the old tree (`simulator/tests/equivalence/freezeReference.py`, 11 s): the 72
    attention + 48 FC DSE builds' timing-only Reports (cycles, every event line, every step, counts, resources),
    the 8 corpora the old case writers produce (75 cases), the DSE rows; sha256 manifest keyed to the commit.
  - Steps 1–5: `core/` (cycleMath, errors, records with structured `PortEvent`s, module with `Params` / `Derived`
    dataclasses and `STEP_METHODS`, graph, engine, stages, environment), `crossbar/`, `modules/` (gemm, dimmTile,
    softmaxOnline, softmaxAccumulator, attentionController, each with a `*Math` class holding the values),
    `workloads/` (fc, attentionHead with `AttentionHeadParams`), `platform/` (platform, prices, area: 6 price
    functions, no Azure-Lily code, no v2 kernel import), `analysis/` (rows, breakdown). Job ports carry their
    fields as control data (`PortSpec.control`), which removed the old `set_job_fields` side channel. One real
    finding on the way: the head workload must read the controller's `RUN_LAT` live (a by-value import broke the
    mutant test, not the results).
  - Gates, all green: the ported module tests (crossbar 258 corpus cases, gemm 160, DIMM 243 GATE 1 + 8 Yosys
    memory lists, softmax 210, accumulator 290, head 14; every closed form, every mutant); `checkEquivalence.py`:
    120 Reports, 120 rows, 75 corpus cases all equal; `differentialRandom.py`: 640 random cases through both
    simulators, values on and off, 0 differences; after the switch `check_head_params` 72/72, the copy lock 48/48,
    `att_priced_72.csv` byte-identical, `breakdown.json` identical, `vtr_dse --self-test`, F2 ALL PASS (25 s).
  - Step 6: `tools/{check_head_params,f1_check,f2_check,copies}.py`, `dse/{att_rows,fc_rows,breakdown}.py`,
    `vtr/{smoke,vtr_dse}.py` and the case writers / generators import the package; `docs/simulator.md` §4.8 and
    `PLAN.md` R1 point at it. The old tree is unused and waits for your cleanup (Needs you 20).
- 2026-10-17: **the folder reorganization** (your request: vtr, dse results, driver scripts and the simulator more
  organized and compact; your "yes. go" with the defaults: results tracked, `work/` cleanup in the script, the 276 GB
  of VTR builds left). One question per folder: `ip/` `top/` (what we build), `oracle/` (what the simulator is
  checked against), `simulator/`, `vtr/` (everything that runs VTR), `dse/` (scripts, `inputs/`, `results/`),
  `tools/` (gates), `work/` (scratch). 11 top-level folders became 9.
  - Moves (copy, then fix the paths; the old places wait for the script): `sim/v2_kernels` → `oracle/v2_kernels`
    (`sim/` gone), `arch/` → `vtr/arch/`, `dse/v2_snapshot` → `dse/inputs/fc_snapshot`, `work/dse` results →
    `dse/results/` (now tracked), `simulator/tests/equivalence/checkEquivalence.py` → `simulator/tests/`,
    `work/f4/arch_page` + `exp/page_data.py` → `docs/architecture_page/` (`page_data.py` ported to the package and
    checked against the old one run on `816807b`: the 720 in-domain builds identical, the 144 out-of-domain differ
    only in the error class name, `RuntimeError` → `ContractError`; `build.py` now writes to `work/arch_page/`),
    smokes → `work/vtr/smoke/`. `tools/copies.py` follows (kernels, arch XMLs, FC snapshot: 25 copies re-made,
    48/48 OK, the lock is keyed by the v2 source so it did not change).
  - One real fix: `dse/rank.py` built two score dicts from a `set`, so the key order of `latency_area.json` changed
    from run to run (a tracked file would churn); they keep the points' order now, and the JSON is identical across
    hash seeds.
  - Checks: copy lock 48/48, twins, lint (9 twins, 0 products), check_head_params 72/72, F2 ALL PASS, checkEquivalence
    ALL EQUAL, rank self-test, `vtr_dse` and `dse_watch` self-tests, `vtr_dse.py --aggregate` byte-identical to
    `dse/results/vtr_att_72.csv`, the 72 build folder names unchanged (the 276 GB of runs stay valid), every
    regenerated result byte-identical to the original (PDFs equal after their date fields; the results page
    differs only in its data paths; one JSON in key order). F1 (probe, lock, twins, selftests 17/17 from
    `oracle/v2_kernels/`, regen of 6 corpora byte-identical to v2, isolation 0 accesses outside v3/) ALL PASS; its
    `rtl` step was not run (it simulates; needs your approval). The first F1 run failed on `dimm_tile` only: its v3
    generator was removed in F3 by `cleanup_f3.sh`, so that entry had been dead since then, not because of the
    reorganization; it is out of `tools/f1_check.py` now (the DIMM corpora are `ip/dimm/gen_cases.py` + GATE 2).
    README.md rewritten as the map plus a command table; PLAN.md, simulator.md, experiment.md,
    simulator/README.md follow.
- 2026-10-17 (later): your cleanup script applied. `simulator/README.md` got a "Use it" section (the build → `run` →
  `Report` → price pattern, a what-if, and a table of which DSE script calls what; every number in its snippet was
  asserted by running it). `energyByRole` existed twice (`rows.py` totals, `breakdown.py` per term); only the
  `breakdown.py` one is left, and `att_priced_72.csv` regenerates byte-identical.
- 2026-10-17 (later still): **`simulator/` flattened** (your remark: too many folders). 7 sub-folders plus `configs/` became
  4: `core/` (+ `crossbar.py`), `models/` (the module models + the two workloads, `fc` and `attentionHead`),
  `platform/` (+ `rows.py`, `breakdown.py` from `analysis/`, and the two JSON configs from `configs/`), `tests/`.
  Imports: `simulator.crossbar.crossbar` → `simulator.core.crossbar`, `simulator.modules.X` and `simulator.workloads.X`
  → `simulator.models.X`, `simulator.analysis.X` → `simulator.platform.X`. Same method as before (copy, rewrite the
  imports, verify); nothing but file locations changed: F2 ALL PASS, checkEquivalence ALL EQUAL, check_head_params 72/72,
  copy lock 48/48, `att_priced_72.csv`, the rankings, `breakdown.json`, 9 figures and the results page regenerate
  byte-identical, `builds.json` (864 builds) identical, no module loads an old path. The old folders wait for your
  one-line `git rm` (Needs you 22).
- 2026-10-17 (DSE, your "what about DSE?"): `dse/` had 5 scripts and 2 data folders, so no restructure; two untidy things
  fixed. (1) `dse/inputs/fc_snapshot/` (a folder with one child) is `dse/fc_snapshot/`. (2) The six shapes and twelve
  configs were copy-pasted (5 and 14 places, 4 simulator tests among them); `dse/space.py` defines them once and
  `att_rows`, `breakdown`, `vtr_dse`, `check_head_params`, `page_data` and the four tests import it (the unported
  `docs/architecture_page/exp/` scripts keep their own). Checks: F2, checkEquivalence, check_head_params, vtr_dse and
  rank self-tests, copy lock 48/48; `att_priced_72.csv`, the rankings, `latency_area.json`, `breakdown.json` and
  `builds.json` regenerate byte-identical; the 72 VTR build folder names are unchanged.
- 2026-10-17 (DSE views; your answer: keep the EDAP view, but classify the results into EDAP and ADP; snake_case stays):
  `dse/results/` keeps the data both views read (`vtr_att_72.csv`, `att_priced_72.csv`, `breakdown.json`) and has one flat
  folder per view: `adp/` (the current view: `latency_area.json`, `dse_la.{png,pdf}`, `dse_la_fc.png`,
  `dse_la_attention.png`, `dse_adp_cross.png`, `dse_results.html`) and `edap/` (the earlier energy x delay x area ranking:
  `ranking_{fc,attention,cross}.json`, `dse_{fc,attention,pareto,cross}.{png,pdf}`, `dse_results_edap.html`). `figures/`
  is gone. `rank.py`, `plot_dse.py` and `results_page.py` write there (the page script writes both pages now; the EDAP
  one used to be an unused function). Every JSON and PNG is byte-identical to the old file, the PDFs are equal after their
  date fields, the ADP page equals the old page after its data paths; the EDAP page builds. File names are unchanged, so
  the published page's PNG names stay valid.
- 2026-10-17 (v2 removed; your words: "untrack and remove the v2/ as now we are fully committed to v3"): the restore point
  is commit `db76d1b`, the tag `v2-final`: v2 as it was on disk, with its 55 files that existed only in the working
  tree (16 edited, 16 new such as `v2/docs/history.md`, `v2/sim/simulator/KERNELS.md` and the attention plots, and
  `v2/work/dse_v1`, whose two plot scripts are sources in `copies.lock`). Not saved: 81 regenerated logs and 38 GB of
  git-ignored scratch (`v2/work` 20 GB, `v2/experiment/vtr/out` 18 GB, stimulus corpora, byte-code). Only two v3 tools
  read v2: `tools/copies.py` now reads its sources from the tag (48/48 with no file under `v2/` opened; a missing tag
  gives 0/48 and `origin/main` 2/48) and `tools/f1_check.py` (the probe's dirty command targets `softmax_study/`;
  `regen` runs the v3 generators only; `369aa21`). You ran `v3/work/tmp/remove_v2.sh --go`: `git rm -r --cached v2`,
  commit `afb1caf` (7,980 files), `rm -rf v2` (39 GB; 944 GB free). Gates on the tree without v2/, all passing: copy
  lock 48/48 and its self-test; check_twins; lint_rtl (9 VTR twins, 0 runtime products); check_head_params (72 builds);
  F2 (24 s); checkEquivalence (all equal); the vtr_dse self-test; the 72 priced rows regenerated byte-identical to
  `att_priced_72.csv`; F1 (probe, lock, twins, 17 self-tests, isolation with 0 accesses outside v3/; 470 s). The root
  `.gitignore` lost its v2 rules; the README, PLAN and `memory.md` say v2 is removed (`d0545ca`). `CLAUDE.md` (your "do
  needs update") is rewritten for v3 (`3bb2cc5`); the old text is `d44e71d`. Dropped from it, and in `d44e71d`: the
  Round 1/2 constants (the 120×120 grid, BRAM counts, replica formulas), the BERT-Tiny constants, the DPE cycle axioms
  and the v2 key-path tables.
- 2026-10-17 (the push; your "drop the first four and junk, build main-v3", then "done"): `main-v3` = `df0c4e3`, one
  commit on `86dc189` with att-kernel's files minus 61 generated files (13.9 MB: 33 auto-generated benchmark RTL files,
  the softmax study's 18 smoke work files, 5 DSE-era run logs, two root logs, `sweep.csv`, the empty `.gitmodules`, a
  `.DS_Store`). Kept after a closer look: the softmax study's 24 per-run VPR logs and `vtr_softmax.log` (its `.gitignore`
  keeps them as evidence), `v1-v2/logs/` (the deliverable's evidence) and the two Azure-Lily CNN sources in
  `benchmarks/rtl`. The push: one fast-forward commit, a 2.7 MB pack; 760 files, 22.7 MB, no `v2/`. You ran
  `drop_generated.sh --go` (`c5c1bf0` on att-kernel, the same 61 files, so both branches hold the same files) and
  `git push origin main-v3:main`. Local `main` now points at `df0c4e3` and is the working branch (its 4 old commits are
  inside att-kernel). The tag `v2-final` and the history stay local, so `tools/copies.py` runs only in this clone.
- 2026-10-17 (one notation; your words: "lets do 1 is the worst, the smaller the better. so parato front remains the same,
  only the ranking needs regenerating but the actual rank does not change"): `dse/rank.py` has one normalizer (value ÷ the
  largest on the workload, geometric mean) for EDAP, its E / D / A factors, latency vs area and ADP; the result files name
  every family figure $G_X$ (`G_EDAP`, `G_E`, `G_D`, `G_A`, `G_ADP`; the cross rows `G_FC`, `G_ATT`, `d`); `plot_dse.py`
  and `results_page.py` use the same names (the EDAP heatmaps use the reversed colormap, so the best cells stay bright).
  Checks against the previous files: the per-family EDAP rank orders are identical; old $G$ × new $G_{EDAP}$ is one
  constant per family (spread at most 7e-16), and so are the new $G_E$, $G_D$, $G_A$ against the old factors; the
  latency vs area and ADP numbers are bit-identical; every Pareto front is unchanged (FC: 128×64, 256×64, 256×128,
  512×128, plus 128×128 on the 3-cost front; attention: 128×64, plus 128×128 on the 3-cost front). Only the EDAP
  cross-family order moved, as expected (the distance depends on the normalizer): 256×64 (d 0.313) and 256×128 (0.330)
  stay first and second, 512×64 and 512×128 swap places 3 and 4, 128×64 stays 5th; its front is unchanged.
  `rank.py --self-test` ALL PASS (26 checks, rewritten for the new direction). `experiment.md` §5 has a notation row,
  §6 and §8 use the names. The published results page is not republished.
- 2026-10-17 (the pass price; your words: "we always fire full crossbar, every time, it is just no reading all row inputs
  when only some rows are used", then "outputs full, fix it and re-price"): `prices.py` prices each ledger key (mode, rows
  used, columns used) on its own: cells, ACAM, output buffer and drain in full, the input-buffer bytes and input port words
  by the rows used; the dead `activeColumns` argument (an ADC term NL-DPE has no component for) is gone. Effect on the 72
  attention builds (nothing but energy changed): e_total −6 % at 128×64, −15 % at 256×64, −27 % at 512×64, −41 % at
  1024×64, −14 % at 512×128, −12 to −15 % at 1024×256, under −1 % at 128×128; an attention pass now costs 13.9 pJ at
  128×64 (14.8 full), 23.0 at 1024×64 (37.3), 91.7 at 1024×256 (103.4). FC: 12 of 48 rows (K < R with V = 1) are
  7.4–39.0 % cheaper. Rankings: the latency vs area view and the ADP cross are bit-identical (no energy in them); EDAP
  per family keeps #1 and #2 in both families (FC 512×128 then 512×256 now, 256×128 third; attention 128×64, 256×64);
  1024×64 rises 9 → 6 in attention and 10 → 9 in FC; EDAP across the families: 256×64 (d 0.340), 256×128 (0.366),
  512×64 (0.369, now on the front), 512×128, 1024×64, 128×64 (6th). Tests: `testFcRows.py` rewritten (the full extent
  reproduces v2's energy exactly; the used extent equals v2 minus the unread rows' input cost, computed from the raw price
  table; 48/48, max relative difference 2.2e-16); `checkEquivalence.py` leaves the 8 re-priced columns to it (the
  reports, counts and the other columns stay equal). Gates: F2 ALL PASS, equivalence ALL EQUAL, head params 72/72, rank
  self-test 26. `dse/breakdown.py` now writes `area_split` and `energy_split` per config (and prints both tables), the
  pass count from the rows' new `passes` column, the mean price paid per pass beside the full-array price; the per-family
  figures have three panels (Pareto front, area split, energy split). Energy splits: attention DPE passes 54–70 %, CLB
  25–40 %, port traffic 4–5 %, memory under 1 %; FC DPE 69–88 %, CLB 2–23 %, port traffic 5–17 %. `dse/` got
  `README.md` (the pipeline, step by step), `run_all.sh` (one command, about a minute) and `data.py` (the two input
  tables, loaded once for `rank.py` and `breakdown.py`); `experiment.md` §5, §8 ($G_E$ columns), §9.2, §9.4, §9.6 and
  `simulator.md` §4.7 state the rule and the new numbers; the page is republished.
- 2026-10-17 (your "these scripts together with the driver should be all placed inside dse/"): `vtr_dse.py` (the VTR
  run of the 72 builds; `--aggregate` rebuilds `results/vtr_att_72.csv` from the run folders) and `dse_watch.py` moved
  from `vtr/` to `dse/`, path lines only (the driver puts `v3/vtr` on its path for `run_vtr.py` and `smoke.py`);
  verified from the new place: both self-tests pass and `--aggregate` reproduces the committed CSV byte for byte.
  `vtr/` keeps the generic flow (`arch/`, `clock.sdc`, `run_vtr.py`, `smoke.py`). `dse/README.md` has the driver as
  step 0 (not part of `run_all.sh`, which never runs VTR). The originals leave with your `git rm`
  (`v3/work/tmp/move_vtr_dse.sh`, which also commits the move as renames).
- 2026-10-18 (your "use the vtr_results.csv and re-price the FC results. and merge the fc_snapshot/ and results/ ...
  naming"): `dse/fc_rows.py` (new, the mirror of the attention row writer) prices the 48 FC rows of `space.py FC_SHAPES`
  × `CONFIGS` with the v3 model on `results/fc_vtr_results.csv` and writes `results/fc_priced_results.csv` (the same
  e_*_pj columns as the attention table: the memory term is `e_mem_pj`, v2's `e_ser_pj`; plus `area_total_mm2`, `edap`);
  `att_rows.py` becomes `attn_rows.py` → `attn_priced_results.csv` (byte-identical to `att_priced_72.csv`);
  `vtr_att_72.csv` becomes `attn_vtr_results.csv` (`vtr_dse.py` writes it; `--aggregate` reproduces it byte for byte).
  `data.py` loads the two priced tables (no simulator run), so `rank.py`'s and `breakdown.py`'s JSONs come out
  byte-identical to the committed ones. v2's `dse_v2.csv`, `vtr_results.csv`, `ranking_fc.json` move to
  `simulator/tests/ref/` as the locked regression reference (copy lock 48/48, 29 forked, `fc_vtr_results.csv` recorded
  as the 48 gemm rows of v2's table); `testFcRows.py` and `checkEquivalence.py` read them there (ALL PASS / rows ok).
  README, PLAN, `dse/README.md` (step 1 is now two writers), `experiment.md` §3.1 and §6, `simulator.md`, CLAUDE.md
  and memory.md name the new files. The old paths (`fc_snapshot/`, the two old CSVs, `att_rows.py`, and the earlier
  `vtr/vtr_dse.py`, `vtr/dse_watch.py`) leave with your `git rm` (`v3/work/tmp/finish_results_layout.sh`, one commit
  with the renames).
- 2026-10-18 (your "so all results are now priced with fixed energy modeling?"): checked, not assumed.
  `dse/check_energy.py` (new, 4 s, part of `run_all.sh`) restates the pass price from the raw price table and prices the
  simulator's ledger of every row with it: the 48 FC rows equal `fc_priced_results.csv` to 1e-13 pJ, the 72 attention rows
  equal `attn_priced_results.csv` within the stored 0.01 pJ, the pass counts and the five role columns agree, and the
  pass price holds at its boundaries (84 cases: 1, 2, 5, 6, R/2, R-1, R rows on all 12 configs; 0 and R+1 rejected; an
  empty ledger costs nothing). The rule moved 12 of 48 FC rows (7-39 % cheaper) and all 72 attention builds (to 41 %).
  Downstream: the JSONs, figures and both pages regenerate byte-identically from the tables (`run_all.sh`); HEAD
  (`bbe3360`) holds the re-priced attention table and everything derived; the FC priced table and the renames are staged
  for `finish_results_layout.sh`. Sized, deliberate rules: outputs full (your decision) vs by the columns used would move
  attention energy 0-4 % (128x256 3.3-4.2 %, 256x256 up to 2.1 %, the others under 1.1 %), because the projection GEMMs
  drain N = d < C columns too (my earlier "only 128x256" was wrong); the zero-padded rows of a partial last row tile
  are read and charged (9 builds, 0.02-0.22 % of their energy).
- 2026-10-18 (the drain rule; your "ensure the latency modeling is correct: only load the used rows, but always drain the
  full output column"): trial and measurements in Needs you 24; the model change is reverted until your go. Under the
  rule F2 fails crossbar (126 P29 cases: `drain_end`, cycles), gemm (96) and dimm (the converter overrun above); softmax,
  accumulator and head pass; the equivalence gate differs on 4 FC reports (`drain_end` only), 56 attention reports and
  22 attention rows. Today's short drains are 0.3 % of the attention passes at C = 64, 3–8 % at C = 128 and the larger
  C = 256 arrays, 100 % at 128×256, and in FC only the 1×512×128 shape on C = 256 (11–14 % of its passes).
- 2026-10-18 (the drain rule, your decision): the trial is reverted (`core/crossbar.py` identical to HEAD, checked), the RTL
  untouched; the timing keeps the early-stopping P29 drain and the energy the full output side (Decisions). Nothing in the
  results changes.
- 2026-10-18 (your edit, then "rerun the run_all.sh ... re-publish"): `core/crossbar.py` drains `ceil(8 C / BUF)` words on every
  pass and no longer takes `colsUsed`; `gemm.py`, `dimmTile.py`, `softmaxOnline.py`, `softmaxAccumulator.py` call it without the
  argument. My re-run of `run_all.sh` reproduces your tables, JSONs and page byte for byte, so the page is republished from them;
  `check_energy.py` run on them: ALL PASS (its step is not in your `run_all.sh`: line 11 is not a command any more). Against the committed results: energy identical on all 72 builds; cycles up on 22 of 72
  (none at C = 64; up to +13.8 % at C = 128; +26 to +83 % at 128×256, up to +62 % at the other C = 256); FC unchanged on all 48
  rows; both latency vs area fronts unchanged; ADP across the families now 256×64 (d 0.478), 128×64 (0.483), 256×128 (0.523).
  Open: with `colsUsed` gone the drained window is C bytes wide while the consumers still slice COLS_USED / K / I bytes, so the
  values path breaks (F2: gemm `cannot reshape (64) into (1,1,9)`, dimm `(64,) into (16,)`, head; testCrossbar still passes
  `colsUsed=`); the timing-only DSE path is unaffected. The fix is to keep `colsUsed` as the window's valid width with the drain
  at C (the form of the 2026-10-18 trial); then the cycle references of the crossbar, GEMM and DIMM tests and the frozen
  equivalence reports need the new drain (Needs you 24, steps 2–5 without the RTL).
- 2026-10-18 (your "yes, fix it and update the test references"): `core/crossbar.py` keeps `colsUsed` as the drained
  window's valid width and sizes the drain from C (`OUTPUT_CYC = ceil(8 C / BUF)`); the four models pass their extents
  again, so the values path works. Test references: `testCrossbar` takes the v2 kernel run at `cols_used = C` as its
  timing witness (values from the expected files; case.json's cycles too where a case drains every column);
  `testGemm` the same where every column is drained, else `pass_engine`'s schedule at cols = C plus L_w (written as the
  charter's TREE_PIPE + 1, not read from the model: a first version read `gemm.SER_LAT` and missed the latency mutant)
  and the COLS_USED output words; the DIMM's converter period becomes `convPeriod(L, C)` = max(load + P, P + 2, the
  drain of C columns + 1) in `ip/dimm/cases.py`, `gen_cases.py`, the tests and `spec.md` (the standalone generator no
  longer overruns); `freezeReference.py` (new) froze the model into `work/equivalence/ref_2026-10-18/`, now
  `checkEquivalence.py`'s default (the 816807b reference stays as the refactor's proof: against it 4 FC reports differ
  in `drain_end` only, 56 attention reports and 22 attention rows). F2 ALL PASS (crossbar 258 cases, 216 sweeps, 5/5
  mutants; GEMM 160, 900, 3/3; DIMM, softmax, accumulator, head), equivalence ALL EQUAL on the new reference,
  `check_energy` ALL PASS. The projection-stream formula gains the drain term, $T_p = \max(\lceil \min(d_m, R)/5
  \rceil + 8, \lceil 8C/40 \rceil + 1)$: within 28 cycles of the simulator on all 72 builds (4,852 without it); the
  projections' median share is 56 % (was 50 %); attention cycles 12k–23k per config (was 12k–22k). `experiment.md`
  §4.4, §9.3, `simulator.md` §4.2, `architecture.md` §1, the DIMM and softmax specs and the page's latency note say so;
  the page is republished. The RTL twins are untouched: `dpe_nldpe.v` still drains COLS_USED words, so the model is
  not RTL-pinned for passes with COLS_USED < C (0.3 % of the attention passes at C = 64, 3–8 % at C = 128 and the
  larger C = 256 arrays, all of 128×256).
- 2026-10-18: the results layout is committed (`ffe0ef2`, your run of `finish_results_layout.sh`; the first run stopped
  at `git rm` of `att_rows.py`, whose staged edit `attn_rows.py` carries, so the script now uses `-f` for that file
  only). Today's work follows as the next commit; gates on the tree before it: F2 ALL PASS, equivalence ALL EQUAL
  (`ref_2026-10-18`, local in `work/`; `freezeReference.py` re-freezes it), check_energy ALL PASS, copies 48/48,
  head params 72/72, rank self-test, `run_all.sh` reproduces every output. `run_all.sh` keeps your commented-out
  `check_energy.py` line.
- 2026-10-18 (your "crossbar area, CLB area, bram area, energy and load cycles, compute cycles, drain cycles (0 if
  hide), Fmax (% to the lowest), geomean across 6 heads for 128x64, 128x128, 256x128, 256x64"): new
  `dse/config_table.py` (definitions first in `experiment.md` §9.3) -> `results/attn_config_table.md`; rows grouped
  by C with R inside; the drain column is the arithmetic mean with the count of heads where it is not hidden (a
  geomean of a column that is 0 on most heads is 0). `--self-test` ALL PASS (38 checks: the drain boundary, four
  hand-computed heads, the three cycle counts == n T_p on 24 builds, the area parts == area_total_mwta on every row).
- 2026-10-18 (your "add 2 more columns: ADP and EDAP ... for 12 configs", then "build both tables into
  config_table.py"): `config_table.py` writes two tables over the 12 configs: (1) the chain relative to the best ADP
  (128×64), whose columns multiply exactly (latency = cycles ÷ Fmax, ADP = area × latency, EDAP = energy × ADP),
  and (2) what is inside (the area parts and total, the energy, the cycles as load / compute / drain not hidden /
  rest and total, Fmax). `--self-test` ALL PASS (149 checks; the chain against rank.py's G ratios at 1e-6 relative,
  since the priced table rounds latency_ns to 0.001 ns; the four cycle parts == the head's cycles on all 72 builds).
  Reading: the rest of the head is the same at every R for C = 64 (4,244 cycles), so rows only add load and
  crossbar area; columns add CLB area (I wide), the rest (longer query runs) and, at C = 256, the drain.
- 2026-10-18 (your "drop the share column, build the critical-path trace"): the share column is gone from
  `config_table.py`. **Traced times** (`simulator/core/trace.py`, `simulator.md` §3.1): a `Time` is an int that
  carries the chain of (label, cycles) segments that reached it; `max` keeps the winner's chain, `+ n` appends a
  segment labeled by the context (the engine: the module's role per step; the crossbar: dpe_load / dpe_compute /
  dpe_drain; the models: the port words and FIFO reads as `stream`, the drain words a consumer takes as
  `dpe_drain`; the rest `logic`). The run's last event therefore holds its critical path, and the segments add up
  to T exactly. Values unchanged (a Time compares, prints and serializes as its int): F2 ALL PASS (9 tests, the new
  `testTrace.py`: 63 checks), equivalence ALL EQUAL, `run_all.sh` byte-identical, `check_energy` ALL PASS.
  `dse/critical_path.py` → `results/critical_path.{json,md}` (self-test 265 checks on the 120 builds: the chain ==
  T, none untraced or negative, the FC closed form per kind, T == the priced tables). **Reading (attention, mean
  share of T over the 6 heads):** DPE compute is 2–23 % everywhere; at C = 64 the path is DPE load 51–62 % +
  stream 15–20 % (the score words into the softmax, one per cycle); at C = 256 the projections are drain-bound
  (128×256: DPE drain 77 %, the loads hidden under the previous token's drain); by module the projections hold
  39–63 % and the softmax 21–37 %. FC: load 50–80 %, the serializer's words 11–53 %, compute 6–17 %. A tie keeps
  the first input the model names. **Cost, measured A/B against HEAD on the same machine:** the chains make every
  run about 3× longer (72 heads 3.4 → 10.1 s; the gate's corpus part 14.6 → 41.9 s; the generators alone
  +10–60 %), so `trace.enable(False)` turns them off for a run that needs no breakdown (then `t + n` is a plain
  int and `breakdown` refuses); on by default, used by `critical_path.py` and `testTrace.py`. The first gate run
  (751 s equivalence, 68 s F2) had external load on top. Scratch of the A/B: `work/tmp/ab_*`, `time_builds.py`.
- 2026-10-18 (your "merge it into dse/config_table.py"): `critical_path.py` is folded into `config_table.py`, which
  now runs every build (timing only, ~15 s) and writes `attn_config_table.md` (table 2's cycle columns are the
  critical path by kind, replacing the projection-formula split; table 3 the shares by kind and by module; per-head
  tables at 128×64 and 128×128; the FC rows by kind) plus `critical_path.json` (every build). The origin's cycle
  (the start) counts as logic / ctrl, so the shares sum to 1. `--self-test` 301 checks on the 120 builds. The two
  leftovers are untracked and yours to remove: `bash v3/work/tmp/drop_critical_path.sh --go` (`critical_path.py`,
  `results/critical_path.md`). Docs: `experiment.md` §9.3 (one block), `simulator.md` §3.1, both READMEs.
- 2026-10-18 (your "add the critical-path breakdown to the results page"): `config_table.py` writes a per-config
  `summary` into `critical_path.json` (geomean T, mean shares by kind and by module); `plot_dse.py` draws
  `dse_critical_path.{png,pdf}` (three panels: attention by kind, attention by module, FC by kind; configs grouped
  by R like the area and energy panels); `results_page.py` adds the section after "Why attention and FC differ"
  (figure, the two share tables, a reading computed from the JSON) and its Latency paragraph no longer quotes the
  projections' share. `config_table.py` is step 3b of `run_all.sh` (36 s end to end; its tables go to
  `work/tmp/config_table.log`). Page republished (version 17). Docs: dse/README, v3/README, CLAUDE.md, experiment.md §9.3.
- 2026-10-18 (your "list out all the mapping parameters / constants, and analytically analyze their impact"):
  `docs/mapping_sensitivity.md` — the inventory (8 mapping knobs with their fixed values and rules, the hardware
  constants BUF / P / the pass grammar / the extent rules / the pass and fabric prices / the tile footprints, the
  evaluation conventions), the closed forms (cycles: the stream $n T_p / P_{proj}$ + the core at the stream floor
  with each stage's period = work / crossbars × τ_I; crossbars: $3P_{proj}(V+1) + N_E + N_{EP} + N_{EXP} + 2 +
  2N_{OC}$; passes per module, checked against the ledger on the 72 builds), the per-knob table, and the one-at-a-time
  sweep `dse/mapping_sensitivity.py` (72 builds × 22 variants, 1.5 min; `results/mapping_sensitivity.{md,json}`;
  self-test 152 checks). Findings: energy is mapping-invariant but for $B_{kv}$ (+4.6 / −2.3 %); the fixed mapping
  sits at the stream floor (adding core crossbars buys ≤ 5 %, removing them costs 8–61 %); $P_{proj}$ is the one
  large lever (−26 % median at 2 copies, −35 % at 4, up to −64 %), unequal across configs (128×64 0.78 vs 1024×256
  0.53 at 4 copies): at 4 copies the C ≤ 128 configs all lie within 11 % of 128×64 in cycles (128×128 1 % faster;
  1024×64 from 1.42× to 1.10×), the C = 256 ones stay 13–26 % slower (1024×256 from 1.88× to 1.26×). Fmax and
  the CLB area of a variant need VTR: the candidates for the next VTR runs are $P_{proj} = 4$ and $N_{EXP} = 4$
  (the latter only at C ≥ 128: the PV log P staging overruns at C = 64, as does X_S = 32).
- 2026-10-18 (your "how much will the mapping knobs impact the area and latency? and can we analytically derive the
  best mapping knob combos"): `docs/mapping_sensitivity.md` §5 + `mapping_sensitivity.py --balanced` →
  `results/mapping_balanced.{md,json}`. The core's optimum is analytic and is the fixed mapping (N_E* = N_EP* ≈ d(1 +
  40/I) → 2d, N_EXP* ≈ 1 + 40/I → 2, N_OC by the floor rule); the projections' is not: P_proj* = min(n, I/B_kv,
  pow2(5 T_p/S)) = 2–16 per build, against the DSE's 1. Balanced: cycles −22 to −52 % per config for +9–19 %
  crossbar area; the configs' cycle ratios to 128×64 collapse from 1.00–1.88 to 1.00–1.20; still 2.0–2.4 × n²/5
  because the softmax block pipeline is 2-deep (period 235 vs floor 205), each run has a PV + acc tail, and the
  QK staging cap I/B_kv (A_CH ≤ NB) keeps large-R / d_m = 768 heads stream-bound. Soft logic / Fmax of P_proj*
  builds unmeasured → VTR candidates. Self-test 229 checks.
- 2026-10-18 (your "find (latency.geomean_min, config) ... how different from our current ADP ranking"):
  `mapping_sensitivity.py --optimize` (270-point grid per build, 13 min) → `results/mapping_optimum.{md,json}`,
  `docs/mapping_sensitivity.md` §6. **The attention ranking does not move:** ADP order = the fixed mapping's with
  one swap (128×128 ↔ 1024×64 at 4/5), EDAP one swap (10/11), the front 128×64 alone in both; so the DSE's
  conclusions are robust to the mapping within the grid. The numbers move: ADP 0.41–0.65 of the fixed per config
  (cycles 0.36–0.60, area +2–8 %), more on the large arrays (the spread compresses). The optimum: P_proj 4–16,
  N_E 2d, N_EP 2d/4d, N_EXP 4, B_kv 16. Assumption: the variant's soft logic and Fmax = the fixed build's (VTR);
  closing it needs a VTR run of the optimal mapping on 2–3 configs.
- 2026-10-19 (your "energy and time breakdown analytically contributed by each stage for the smallest and largest
  attention size ... plain English"): `docs/attention_stages.md` — the four stages as passes (τ, the pass price), the
  crossbars per stage from the mapping (3P_proj V, N_E, N_EXP + 2, N_EP, 2N_OC; the rate rule N ≥ 5dτ/I ≈ d(1 + 40/I)
  → 2d), the passes per stage, the energy (E ∝ n²d·p(R,C)/I: cells fired per useful element RC/I; the farms 90 %;
  the CLB part fixed) and the time (the projection stream n T_p/P_proj vs the port-bound core) with the per-stage
  tables for JetFormer-150P and ViT-B/16 at 128×64 and 1024×256 (simulator numbers).
- 2026-10-19 (your "pipelined time diagram, analytical equation ... sweep I ... bake this to a new HTML page"):
  `dse/stage_analysis.py` (the two case-study heads × 12 configs: per-stage tables, the Gantt intervals at 128×64 and
  1024×256, the closed-form cycle and energy models and their errors, the sweep over square arrays; self-test 284
  checks), `dse/plot_stages.py` (the time diagrams, the sweep), `dse/stages_page.py` (the page, KaTeX from cdnjs) →
  `results/stages/`; `space.py CASE_STUDY`. Models vs the simulator: energy within 0.0 / 0.4 %; cycles within
  12 / 16 %, always low (the accumulator's rescale + LOG kinds pipeline only partly: the measured block
  period at I = 64 is ~290 vs the model's 209 — a finding: at d = 64 the o-carry at the floor rule's N_OC = 8 does not
  keep up, and the optimizer's N_EP = 4d picks were lifting its cap). `docs/attention_stages.md` §6. Page published:
  https://claude.ai/artifact/3Eh8TjzsdS3ggVeB2qkWmd (the KaTeX stylesheet inlined from `dse/katex.min.css` and its 20
  woff2 fonts published beside the page from `work/katex/fonts`, fetched on demand: the viewer admits only the
  artifact's own files). Two earlier batches + this one uncommitted, on your go.
- 2026-10-19 (your "bake the 3 equations ... coarser granularity: projection, tiled QK, online softmax, tiled PV and
  output rescale"): the stage page's time diagram has one lane per stage (the units merged), the accumulator is
  named the output rescale everywhere, and the three laws (latency n T_p + n S/5 or S T_p + n²/5; energy
  E_fixed + 2n²d·p(R,C)/I with p = 0.17 C + 0.00016 RC pJ; area A_CLB(I) + N_xbar·tile) sit on the page with a
  per-head table of their terms at 128×64 and 1024×256 (`stage_analysis.py` `laws`), and in `attention_stages.md`
  §5. The latency law is a scaling law, not the model: the rest of T is the block pipeline (1.0–1.5× the floor)
  and the run tails, which the schedule model carries.
- 2026-10-19 (your "bake this into HTML ... assumptions of every subsection as bullets, plain sentences"): the stage
  page's model section is the named per-stage model (T_projection_token/stream, T_QK, T_reader, T_EXP, T_softmax,
  T_PV, T_output_rescale, T_block, T_stream_bound / T_core_bound, the explicit overheads T_fill / T_first_block /
  T_readout / T_tail, T_head; E_* per stage with the CLB adds and compares in closed form; A_* per stage +
  A_CLB(I)), each subsection with bullet explanations; `stage_analysis.py` implements it literally (self-test 334
  checks). Errors vs the simulator: cycles ≤ 12 % (JetFormer) / 17 % (ViT, 11 of 12 within 6 %), energy ≤ 0.1 %, area exact.
  Two findings on the way: (1) the output rescale's period is set by its loop through the two-block α ring (E6):
  (T_EXP + T_PV + W τ + 2τ)/2 ≈ 273 at I = 64 vs the reader's 205, so the ring depth, not N_OC, bounds the core
  (the serialized-two-passes guess was 60 % off at S = 128); (2) when the stream is slower than the core, the first
  run is pinned to it and the other runs follow: T_stream_bound = stream + max(1, N_run − 1)·N_block·T_block.
  Page version 7; `attention_stages.md` §5 mirrors the equations.
- 2026-10-19 (your "make the HTML display wider", "I dont get the sweep here ... overlapping ... whats the insight"):
  both pages full-width (`results_page.py` CSS, shared by the stage page: the 1180 px wrap and the 70–80 ch prose caps
  lifted, a 24 px gutter; a figure fills the width but never grows past its own pixels). The sweep rebuilt on the
  DSE's own grid instead of square arrays: one curve per C against R, four panels per head (cycles, energy, area,
  cycles × area relative to 128×64), lines = the closed forms, markers = the simulator, no point labels
  (`stage_analysis.py` `grid` + `gridChecks`/`gridMutants`, self-test 424 checks; `plot_stages.py`; `stages_page.py`
  `sweep_notes`, the bullets computed from the grid). Findings, asserted by the self-test: JetFormer-150P's time is
  flat in R (no row beyond d_model = 64 is loaded) and grows with C through the drain; ViT-B/16's grows with R
  (24.4k → 57.2k cycles at C = 64) and C = 128 is the fastest at every R, because the core left after the stream,
  max(1, N_run − 1)·N_block·T_block, is smallest at S = 128 (7.9k vs 13.1k at S = 64 and 13.9k at S = 256); energy
  rises with R at every C once R ≥ C, and 128×256 (R < C: twice the passes, each draining 256 columns) costs more
  than 256×256; area and cycles × area rise with R and with C everywhere; 1024×256 costs 4.4× (JetFormer) and 5.4×
  (ViT) the product of 128×64; ViT's 128×128 is 9 % faster but 31 % larger (1.19×). Stage page version 9, results
  page version 18; `attention_stages.md` §7 rewritten.
- 2026-10-19 (your "does our mapping unintentionally favor the small crossbar ... my advisor is not convinced ...
  something between the general description and the technical details"): the one-page brief
  `dse/stages_brief.py` → `results/stages/brief.html`, published at https://claude.ai/artifact/9yDxh6dUnPuCru5iSPAgB2
  (private; share it before showing), with `stages_costs.png` (`plot_stages.py costs`: stacked bars of the critical-path
  cycles, the energy and the area by stage on the 12 arrays, both heads). Its argument, every number from the data:
  (1) the projections' crossbar count is set by capacity, every other stage's by bandwidth (the ports needed to keep
  pace with the score stream), and the array does not change a port; (2) a crossbar converts 3.0 → 4.8 values per cycle
  from I = 64 to 1024 while firing R·C cells, so a unit of bandwidth costs about 23× more cells at 1024×256 than at
  128×64; (3) at 128×64 → 1024×256 every stage's cost rises (ViT: projections 8.7k → 41.5k cycles, 18 → 3 tiles; QK + PV
  energy +37 %, 92 % of the head; tiles 32×; soft logic + memory 67 % of the area) and the only gain, 1.4× per crossbar
  in the farms, is one the softmax reader never lets a stage use; (4) the knob optimum (`mapping_optimum.json`) cuts
  every ADP to 0.25–0.79 of the fixed mapping and swaps only ranks 4 and 5; S = min(n, I) and the full-column drain
  cost the large arrays about 10 % (ViT) and up to 40 % (JetFormer at C = 256) by the equations, far below the 2.3×
  area gap; (5) FC's 2048 × 256 is 64 tiles of 128×64 or 2 of 1024×256 (capacity-set: its area falls with the array,
  0.74 → 0.19 mm², cycles 54 → 269). Line: attention needs ports, not cells. Answer to the question: the fixed mapping
  does tilt the field (P_proj = 1 exposes the stream, S = I, the drain rule), but the ranking is structural, and the
  knob sweep was already done and did not move it. `attention_stages.md` §7 points at the brief.
- 2026-10-20 (your "add this pass period table to the brief"): the brief's section 2 carries the pass period of one
  crossbar I by I (load ⌈8I/40⌉, the 8 bit-slices, τ(I), values per pass, values per cycle, cycles per value =
  1/5 + 8/I) with the drain rule and where the two constants come from (the hard block's 40-bit port and 8 bit-slices,
  gated against the RTL on 64×64). Brief version 2. Your questions settled on the way: doubling a bandwidth-set
  stage's crossbars halves that stage's time, doubles its tiles, leaves energy at 1.000 (per-pass prices, no static
  term) and moves the head 0–4 % (the reader and the rescale loop pace it); the DIMM and softmax lanes are flat
  across arrays because R never enters once R ≥ C, C enters only through 8/I, and the reader is soft logic.
- 2026-10-20 (your "why tiled QK launches then waits ... no continuous pipeline", then "make it simpler ... draw a
  better explaining timing diagram"): the stage page (version 10) has a step-by-step diagram of JetFormer-150P at
  128×64 (`plot_stages.py explain` → `stages_explain_<head>.png`, from the per-process steps that `stage_analysis.py`
  now stores under `gantt[cfg].steps`; self-test 435 checks: the pipeline order of the first steps and, for one-run
  heads, the first score job after the last query). What it shows: the QK lane's early activity is the per-token Q/K
  conversions (8 cycles each, in step with the 21-cycle stream); a score job needs all S queries of its run, and with
  S = n = 32 (one run) the first job waits for the last token (starts at 711, the stream ends at 683; the keys of block
  0 were ready at 347); then block 0 passes through score job → tile read → EXP → PV → rescale, each starting when the
  one before delivers, block 1 111 cycles behind, then the readout (36) and the flush (82): the 596 cycles after the
  stream are one pipeline latency plus the tails, not throughput, and more crossbars would not shorten them. The
  steady-state gaps of ViT's later runs are the two-block ring: block k + 2's tile read starts when PV finishes block
  k (measured 299 cycles per block against the reader's 208).
- 2026-10-20 (your "what is readout? why do the rescale blocks overlap but the PV jobs not?"): the diagram's two run
  boxes are named for what they are (version 11): the log l read-out (E7: the softmax sends each query's final
  normalizer to the accumulator, one row per cycle, S + 4 cycles) and the normalization O = o / l (the accumulator's
  epilogue: EXP passes over its groups that emit O8 on E9). The overlap: the accumulator has two crossbar groups (EXP
  for the rescale, LOG for the o-carry) with per-wave waits (rescale(b, w) needs LOG(b − 1, w) and the block's log α),
  so block b's rescale waves run on the EXP group while block b − 1's LOG waves finish on the LOG group; a PV job runs
  all its waves on the one lock-step farm, so jobs queue on it. Both statements are in the page's bullets.
- 2026-10-20 (your "why do read tile 0 and 1 have a stop; why is softmax block 1 longer; simplify the diagram for the
  advisor"): (1) the tile read follows the score words as the QK farm delivers them; at this head the QK job period
  (111 cycles) exceeds the tile read (104), so the reader waits 7 cycles per block for the next block's first scores
  (tile 1 decided at 862 when its first word arrived; at ViT the reader is the slower one and there is no stop);
  (2) block 1 carries the carry-EXP pass that merges the running (m, log l) with block 0's, which block 0 does not
  have: 54 cycles from its wait to its retire against 34 (`softmaxOnline.core`, b == 0 skips carryExp); (3) the brief
  (version 3) gets section "2. The head in time": `plot_stages.py simple` → `stages_simple_<head>.png`, the
  step-by-step diagram reduced to one box per block per stage with the stream, the wait for the last query, the
  chain and the tails, four bullets; the later sections renumbered 3–7. The detailed diagram stays on the stage page.
- 2026-10-20 (your "row conversion = reshape?; the small gap inside block 0; the same plot for ViT"): (1) the row
  conversion is the LOG converter pass, one crossbar in LOG mode per int8 input channel turning a token's Q, K or V
  row into log bytes so the DIMM can multiply by adding (`dimmTile.converterA/B`); PV's probabilities arrive as log
  already, so only its V port has one; (2) the thin lines inside block 0 were the drawn edges of the next block's box,
  which starts a few cycles before the previous ends (QK 5, PV 4, the softmax's next tile read 140, the rescale 67):
  not idle time; the boxes are now drawn without edges and the later block lighter; (3) `plot_stages.py simple` draws
  both heads at 128×64 (many blocks: no block labels, the runs bracketed above); the brief (version 5) shows ViT below
  JetFormer: the first run starts after its 64 tokens at 2,230 and overlaps the stream to 8,724 at the stream's pace
  (a 16-key block per 544 cycles); the later runs at 309 cycles per block, the two-block softmax–PV hand-over.
- 2026-10-20 (your "use the math annotation to mark what every stage is doing"): the three time diagrams carry the
  stage equations (`plot_stages.py STAGE_MATH`, `CONVERT_MATH`, mathtext): lane labels q_t, k_t, v_t = x_t W_Q, ...;
  S_b = Q K_bᵀ; m, l running, P_b = e^{S_b − m}; O_b = P_b V_b; o ← α o + O_b, O = o / l; the conversion bars log q_t,
  log k_t and log v_t; the boxes with room carry their block's equation, the log l read-out and O = o / l boxes too.
  Both captions define the notation. Brief version 6, stage page version 12.
- 2026-10-20 (your "the y-axis labels just need projections, QKᵀ, online softmax, PV, output rescale; the ViT
  interleaved colours look like two PEs"): the lanes are named so (`LANE_DISPLAY`), the equations stay in the boxes
  and the captions; the many-block diagram uses one colour per lane (the alternating shade only told consecutive
  blocks apart, the blocks are not different units: one QK farm, one PV farm, one reader; only the softmax's EXP
  passes alternate between its two crossbars, by wave). The few-block diagram keeps the lighter overlapping block,
  which its bullets explain. Brief version 7, stage page version 13.
- 2026-10-20 (your "another subplot for 1024×128, so 4 plots: 2 heads × 2 configs, to see how the time scales with
  the array"): `stage_analysis.py DIAGRAMS = (128×64, 1024×128)` stores the per-process steps of both (self-test
  440 checks, the step checks run on them too); `plot_stages.py simple` draws one head at the two arrays stacked on a
  shared time axis (`draw_simple` per subplot; the token period from the model's T_projection_token, so JetFormer's
  drain-paced 27 at 1024×128 is right; the texts sized to their boxes); the brief (version 8) shows the two pairs
  with a scaling bullet each: JetFormer 1,279 → 1,532 (+20 %): the token 21 → 27 by the 128-column drain, the time
  after the stream 596 → 663; ViT 24,395 → 51,659 (2.1×): the token 34 → 162 (18 → 3 tiles, so 3 ports), the stream
  8,724 → 41,489, the first score block at 20,787 instead of 2,230 (S = 128 needs 128 tokens), 2 runs instead of 4,
  the time after the stream 10,170 against 15,671.
- 2026-10-20 (your "or should it do 1024×256?"): yes, the pair is 128×64 and 1024×256 (`DIAGRAMS`), the array every
  table of the brief compares against and the DSE's extreme; for ViT it is also the S = n case: one run, the first
  score block at 41,523 right after the stream ends at 41,489, the head 58,307 (2.4×), the time after the stream
  16,818 against 15,671. JetFormer: the token 21 → 53 (the 256-column drain), 1,279 → 2,579 (2.0×), the time after
  the stream 904 against 596. Brief version 9; self-test 435 checks.
- 2026-10-20 (your "I just need the pipeline time, no analysis; a separate HTML to share with my advisor"):
  `dse/stages_time.py` → `results/stages/time.html`: the two pairs (each head at 128×64 and 1024×256 on one time
  axis) with the lane legend and the notation in the lede, one caption line each, nothing else. Published (private;
  share before showing).
- 2026-10-20 (your "what is 2 key blocks? 2 blocks at a time?"): a block is [S queries × 16 keys], the keys cut into
  n / 16 blocks taken one after another within a run (the online part: m, l updated per block); "2 key blocks" was
  JetFormer's 32 keys in 2 blocks. The titles and captions now say "the n keys in B blocks of 16, one block after
  another" (time page version 2, brief version 10).
- 2026-10-20 (your "make the mapping visual and intuitive without the implementation details ... an animation of the
  dataflow ... together with the brief"): `dse/dataflow.py`, the animated dataflow board at the top of the brief's
  section 2: an SVG board per array drawn from the simulator's step log (the DIAGRAMS arrays): the token stream into
  the projection tiles drawn to scale with one port each (18 tiles and ports at ViT 128×64, 3 at 1024×256), the log
  rows collecting into the run's S queries and the key and value blocks, the QK farm, the softmax reader pipe and
  EXP, the PV farm, the rescale and the output; two arrays on one clock with play, speed and a scrubber; the time
  diagram with a cursor under each board; the head switchable. No FIFOs, credits, jobs or controller: every motion is
  a step. Self-test 26 checks: the series sizes, the query gate, and the script run under node with a stub DOM
  through both heads. Brief version 11.
- 2026-10-20 (your "the labels and dataflow are not shown completely"): rendered in headless Chrome
  (`/usr/bin/google-chrome`, a throwaway profile in `work/tmp/flowcheck/`): the side-by-side boards shrank the text
  to about 7 px, four label pairs collided, the rescale column ran off the board and the strip's lane names overlapped.
  The board is redrawn (`dataflow.py`): one board per row at full width (1500 × 424 units), fixed columns with every
  label inside its column, the tiles at one true scale (1 unit = 8 rows or columns), real subscripts and superscripts
  (tspans), arrows that light up and carry a packet during each hand-over, the current key and value blocks outlined
  and the run's queries bracketed. Self-test 32 checks: plus a layout check in headless Chrome with IBM Plex loaded
  (every label inside its board, no label on a label or on a drawn shape, at ten times per head) and a planted
  overlap it must catch; `--shot HEAD FRACTION` writes a screenshot. Brief version 12.
- 2026-10-20 (your "I cannot see data flow into and out of W_Q W_K W_V; 'rows in the log domain' and 'farm' are
  misleading; plot the actual transfer, how the computation happens in one crossbar or per token, and the flows
  between stages"): the board is now driven by the crossbar passes themselves. `stage_analysis.py passEvents` stores,
  for the DIAGRAMS arrays, each token's projection pass (load start/end, compute start, last bit-slice, drain
  start/end, the row's output start/end; the K and V tiles run in lock-step with Q, asserted), every QK and PV job's
  waves, the softmax's exp passes and retire per block, and the accumulator's rescale/LOG waves per block and its
  normalization waves per run. `dataflow.py` panels: (1) projections, one token at a time: x_t → one W_Q tile
  enlarged with its true proportions (the used rows × d weights inside the R × C array; the input bar filling with
  the used rows at 5 per cycle; 8 bit-slice marks; the output bar sweeping all C columns, the used ones blue) →
  q_t, k_t, v_t → stores, plus all tiles drawn to one scale lit in lock-step; (2) the Q, K, V stores (relabelled
  from "rows in the log domain": "stored as logs, so the products become adds"); (3) attention, one key block at a
  time, as matrices of their true shapes (each board to its own scale, the sizes printed): S_b = Q K_bᵀ, P_b with
  m, l, O_b = P_b V_b, o, O, each filling smoothly wave by wave or pass by pass; "farm" replaced by "N crossbars,
  W waves, a pass: I products". The layout check now treats lines as solid (a label on the old broadcast line was
  missed before). Self-test 64 checks (the pass order load < compute < drain, the next load after the last
  bit-slice, 5 values per cycle in, all C columns out, the waves inside their jobs, the node runtime over 201 times
  per head with finite geometry, the Chrome layout check, a planted overlap). Brief version 13.
- 2026-10-20 (your "in 1024×256 the output rescale bar has an idle interval: rendering or mapping?"): rendering. The
  accumulator's run step starts at its first output word, so the normalization passes' load and bit-slices (25
  cycles at I = 64, 64 at I = 256) were drawn as idle; at JetFormer 1024×256 that showed as a 66-cycle gap (block 1's
  LOG wave drains at 2,459, the O = o / l pass loads from 2,462, the bar started at 2,526). `stage_analysis.simulate`
  now starts the drawn run step at its first normalization pass (gantt lanes and steps), and the self-test asserts
  every pass lies inside its drawn step (normalize, rescale, QK, PV; 694 checks; the old data fails it). Only this
  lane was affected (every other lane starts at or before its first pass). Brief version 14, time page version 3,
  stage page version 14.
- 2026-10-20 (your "I didn't see the log, exp and reduction happen; how do we reflect the novel log-domain mapping
  in the animation?"): the board's fourth panel, "how a block is computed: the log-domain mapping" (F1–F7 of
  `architecture.md`): three bands, the log domain (soft logic: + and − of logs), the crossbars (identity weights:
  EXP ↓, LOG ↑) and the linear domain (soft logic: adder trees, max), with one column per operation: the operands
  through the LOG converters; QKᵀ as log q + log k → EXP ×N_E → Σ over d with the signs → s; the softmax as max → m
  and log P = s − m with no crossbar (a score is already a log) → EXP ×N_EXP → Σ over 16 → l, then the carry LOG →
  log l; PV as log P + log v → EXP ×N_EP → Σ over the 16 keys → O_b; the rescale as log α + lo → EXP → ± α o + O_b →
  LOG → lo (o stays a log between blocks); the normalization as lo − log l → EXP → O. Each operation lights in the
  phase of the simulator's pass that performs it: the adds during the load, the conversion during the 8 bit-slices,
  the trees during the drain (`stage_analysis.passEvents` now stores the four phase times of every wave, the
  accumulator's EXP and LOG waves apart, and the softmax's carry window). Two count lines give one block's
  operations from its shapes (ViT at 128×64: 65,536 adds of logs, 65,536 EXP in 8 waves × 128, 64,512 tree adds →
  1,024 scores; ...). Self-test 80 checks (phase order of every wave, block 0 without rescale waves, the carry window,
  the node runtime, the Chrome layout check with a node's own label allowed inside it, a planted overlap). Brief
  version 15.
- 2026-10-20 (your "make the log-domain mapping the primary animation, explicit dataflow in and out, no token
  numbers, no technical details, just the mapping with the timeline, embedded in the Attention head in time page";
  your answers: the full chain F1–F7, both arrays on one clock, one key block as the packet, only the animation and
  the timeline on the page): `dataflow.py MAP_SCRIPT` / `map_section`, the mapping-first board: three bands and one
  column per operation, x·W_Q,K,V → LOG↑ → log q, log k, log v → (log q + log k → EXP↓ → Σ over d, ± → s) → (max
  over 16 → m; s − m = log P with no crossbar → EXP↓ → Σ over 16 → l → LOG↑ → log l) → (log P + log v → EXP↓ → Σ over
  16 keys → O_b) → (log α + lo → EXP↓ → ± α o + O_b → LOG↑ → lo) → (lo − log l → EXP↓ → O); every edge labelled with
  its data (q·k, P, l, log P, log α, log v, O_b, o, lo, log O ...), the long routes log P, log α, log l above the log
  band; one dot per stage in the block's colour travelling the edge of the current phase (adds during the load,
  the conversion during the bit-slices, the trees during the drain) and the hand-over edges between stages; the
  operation lit meanwhile; the status line names only "QKᵀ block b", "softmax block b" ...; no counts, waves or
  token numbers. `stages_time.py` rebuilt around it (lede + four reading notes + the animation + the notation;
  self-contained, the static figures removed). The layout check now tests polylines segment by segment (an L-shaped
  route's bounding box is not the route) and reports the boxes behind each issue; the self-test runs both boards
  under node and Chrome with a planted overlap each (84 checks). Time page version 4.
- 2026-10-20 (your "group the mapping blocks into Projection, QKᵀ, online softmax, PV, rescale; mark the crossbars
  allocated and the instances"): the mapping board's columns sit in five dashed module frames in the lane colours,
  each with its name and counts at its foot: Projection (3·P_proj GEMMs, 3·P_proj·V crossbars), QKᵀ (1 DIMM tile,
  N_E EXP + 2·P_proj LOG), online softmax (1 instance, N_EXP EXP + 2 carry), PV (1 DIMM tile, N_EP EXP + P_proj LOG),
  rescale and normalize (1 accumulator, N_OC EXP + N_OC LOG; the normalization's EXP marked "shared"); every crossing
  carries its count (×128, ×2, ×8 ...). The LOG converters moved into the tiles that own them: q, k into the QKᵀ
  tile, v into the PV tile over its own route from the projections. The self-test asserts the module counts equal
  the simulator's per-stage crossbar totals (board data `crossbars`, `P_PROJ`). Board 1600 × 520 units.
- 2026-10-21 (your advisor's questions on the time page: does the projection take longer on the large array, why does
  only ViT on 128 × 64 overlap the projection with the core, and where are the per-operation pipeline charts with
  loading, compute and unloading): answered in chat, and the charts built as a new page for sharing,
  `dse/pipelines.py` → `results/stages/pipelines.html`, https://claude.ai/artifact/SXc2GZ3QzTgdjBbWH5HRK7 (private;
  version 1). The simulator runs (timing only) with every crossbar's passes recorded; per operation (projection, LOG
  conversion, DIMM, online softmax, output rescale) a few consecutive passes at 128 × 64 and 1024 × 256 on one scale,
  the whole head as two strips per crossbar group (input side: load, compute; output side: read-out), and the
  stage-length table. Facts the answers quote, all asserted by `--self-test` (110 checks, incl. Chrome layout):
  - Projection per token: JetFormer 21 → 53 cycles (read-out bound at 1024 × 256: 64 inputs load in 13, but all 256
    columns read out in 52); ViT 34 → 162 (load bound: 768 inputs through 6 ports, 128 each, 26 cycles, against one
    port, 154 cycles). Whole projection: JetFormer 687 → 1,718; ViT 8,719 → 41,526.
  - Overlap: a run holds S = min(n, I) queries (the softmax carry passes are S × S). ViT on 128 × 64 is 4 runs of 64:
    QKᵀ starts at 2,240 while the projection runs to 8,719. The other three cases are one run holding every query:
    QKᵀ starts after the last token (JetFormer 721 after 687, 1,721 after 1,718; ViT at 1024 × 256: 41,541 after
    41,526).
  - The advisor's ordering "load largest, then compute, then unload" holds only where many numbers go in (the
    projection). Compute is always the shortest (10). The identity crossbars of QKᵀ, PV, softmax and rescale load and
    read out the same I values (13 and 13; 52 and 52); the LOG converters and JetFormer's projection at 1024 × 256 are
    read-out bound. Back to back a crossbar starts a pass every max(load + 8, read-out + 1); a DIMM tile starts a new
    key block only on idle crossbars, so the last read-out of each block is not hidden.
- 2026-10-21 (your "can we derive the similar animation pipeline diagram of each operation? what's the diagram he
  wants, the pipelined timeline?"): yes, the textbook pipeline diagram, at two levels: inside an operation (rows =
  consecutive crossbar passes, each split into load / compute / read-out, staggered so the read-out of one pass sits
  under the next pass's load) and for the full head (rows = the core's crossbar groups, one key block followed through
  them, its neighbours faint, so the operations of different blocks overlap). The earlier timelines were resource
  views (one lane per operation, one bar per block): they show when a unit is busy, not the stages inside it. Built
  into `dse/pipelines.py` → https://claude.ai/artifact/SXc2GZ3QzTgdjBbWH5HRK7 version 2 (private): per operation an
  animated board of the crossbar pipeline over the pass diagram with a cursor, both arrays on one clock; the boards show
  every pass the crossbars hold (the read-out-bound projection at 1024 × 256 shows three tokens in flight: one
  waiting for the array, one held for the output port, one reading out). The full-head chart follows the middle key
  block of the last run: in ViT the QKᵀ runs two blocks ahead of the softmax (block 9 in QKᵀ while block 7 is in the
  softmax and block 8 waits), about 3 blocks in flight at 128 × 64 and 4 at 1024 × 256. Self-test 131/131 (the
  page's board texts equal the Python twin of the state rule at every sampled cycle; layout; planted faults).
- 2026-10-22 (the plan you approved: the row-parallel crossbar area model, area side first; your notes: "we only need
  64x64 for functional validation and 256x128 for VTR smoke"). Every check is listed below with its result.
  - **Docs first.** `experiment.md` §2.1 (the 8 configs), §3.1, §4.3 (32 FC rows, 48 builds), §5 area row, the new
    §5.1 (the tile rule, its constants and sources, the table, why tall narrow arrays grow most, the legacy rule), §8–§9
    rewritten. Also `simulator.md` §4.7, `architecture.md` (the configs, the planned interface), the three decision rows
    above, both READMEs and `CLAUDE.md`.
  - **Code.**
    - `simulator/platform/nl_dpe_tile.json` (new, v3-owned): the pins, the DAC, the COFFE local crossbar per R with its
      provenance, and the legacy tiles read from the 12 XMLs.
    - `area.py`: `logicAreaUm2` (the platform's per-unit areas with max(R, C) buffers, plus the DACs),
      `localCrossbarUm2`, `blockAreaMwta`, `tileShape` (pins and area to W x H) and `footprint(R, C, rule)`;
      `wcFootprint` is gone. `areaWcMwta`, `withVtr` and `rows.fcRow` / `attentionRow` take the rule;
      `testFcRows.py` and `checkEquivalence.py` use `rule="legacy"`.
    - `space.CONFIGS` holds the 8 configs. Every count that followed the 12 now follows it (`data.py`, the self-tests
      of `vtr_dse.py` and `config_table.py`, `dse_watch.py`, `plot_dse.py`'s grid with the C > R cell left empty,
      `results_page.py`, `testDimmTile.py`).
    - The stage analysis' large array is 512×256 (`EXTREMES`, `DIAGRAMS`, the pipelines self-test's pace table:
      53 / 111 cycles per token by the formula). `stages_page.py`'s sweep notes are indexed by (R, C).
    - `vtr/gen_arch.py` (new) writes the 8 row-parallel XMLs to `vtr/arch_rowpar/`. The diff from the template is only
      the tile's height, width, area, I and O, the clock's Fc 0, wc / wc_slice / nl_dpe's pins, and the directs.
  - **Tiles, H x W cells, legacy → row-parallel** (per crossbar, at 2239 µm² a cell):
    | array | 128×64 | 128×128 | 256×64 | 256×128 | 256×256 | 512×64 | 512×128 | 512×256 |
    |---|---|---|---|---|---|---|---|---|
    | legacy | 5×1 = 5 | 11×1 = 11 | 3×2 = 6 | 4×3 = 12 | 6×4 = 24 | 4×2 = 8 | 5×3 = 15 | 6×5 = 30 |
    | row-parallel | 3×2 = 6 | 3×4 = 12 | 5×2 = 10 | 5×3 = 15 | 5×5 = 25 | 9×2 = 18 | 9×3 = 27 | 9×4 = 36 |

    64×64 (validation only) is 2×3 = 6. All 80 priced rows carry these tiles: crossbar area = count × cells × 66,117,
    the total area sums, and VPR's crossbar count equals the model's.
  - **Checks**, logs in `v3/work/logs/*_rowpar.log`:
    - F2 10/10 (38 s, no access outside v3/), with `testArea` 111 checks. Eight planted faults in the area model were
      all caught, after a pin-count check was added for the two (the control and status pin counts) that the 9
      arrays alone cannot catch.
    - `checkEquivalence` ALL EQUAL under the legacy rule (72 + 48 reports and rows, 8 corpora). `testFcRows` 48/48
      equal to v2.
    - `check_head_params` 48 builds; `copies` 48/48; `check_twins`; `lint_rtl`.
    - `gen_arch --check`: 8/8 XMLs, and 8 of 8 planted faults caught.
    - Self-tests: `vtr_dse`, `rank` (26), `config_table` (216), `check_energy`, `dse_watch`, `stage_analysis` (580,
      with the page's claims on the new grid), `pipelines` 131/131, `dataflow` (92).
    - `run_all.sh` completes.
    - Read-only pre-check: the 9 arrays incl. 64×64 pass every module's domain gate and `check_head_params`.
  - **Results** (`experiment.md` §8; an area-only update, pessimistic for the larger arrays until the timing pass):
    - FC front 512×256 → 256×256 → 256×128 → 256×64 → 128×128 → 128×64. 512×128 drops off it (27 cells, 68 % used).
    - Attention front 128×64 alone.
    - Cross front 128×64 (d 0.539) and 256×128 (0.611). 256×64 leaves it: its tile grew +67 % against +20 % at
      128×64.
  - **Page text that the new data made wrong, now computed from the data:**
    - FC area falls with the array, but not at every step: at R = 512 with C ≤ 128 it rises again.
    - At C = 256 the load is still 32–36 % of the attention path; it no longer "nearly vanishes" (128×256 is gone).
    - The farms are 80–91 % of the energy, not "90 %".
    - ViT's projection is 34 → 111 cycles per token.
    - The memory note counts 12 builds.
    - The FC EDAP ranking is no longer v2's.

    The claims that depend on the data's pattern are asserted by the page scripts.
  - **The 12-config results** before this pass are kept in `v3/work/snapshots/results_12cfg_2026-10-22/`.
- 2026-10-22 (the bit-plane pass, phases 1 and 2: "do 1 and 2"; docs, then the simulator; no RTL, no runs). Logs in
  `v3/work/logs/`.
  - **Docs first:**
    - `ip/xbar/spec.md` (new, the crossbar charter) and `ip/gemm/spec.md` (new);
    - the DIMM, softmax, accumulator and head specs, each with its changes in §10;
    - `architecture.md` §1, §3 (plane framing, E0–E9), §4.3–§4.7, §5.2, §5.5, §6, §7;
    - `simulator.md` §3–§4 and `experiment.md` §4.4, §5.
  - **Design numbers** (model-only until the RTL pass):
    - the crossbar: T(M) = 10M + 8;
    - the GEMM: $L_W$ = tree + 1;
    - the DIMM: `START_LAT` 10 ($A_{GRP}$ = 8), `OUT_LAT` = 10 + log₂ K, converter period 10, $E_{wp}$ = 4 in the
      head;
    - the softmax: `CT_LAT` 2, `MAX_LAT` = log₂ min(I/8, B_kv) + 2, `FEED_LAT` = `MAX_LAT` + 10, `SP_LAT` 3,
      `GO_LAT` 2, `E_LAT` 1, `LA_LAT` 1, `E7_LAT` 2;
    - the accumulator: `PRE_LOG` 17, `PRE_EXP` 10 (a job decides ahead of its leader), `E9_LAT` 10;
    - the head: `LOADX` 8.
  - **Code:**
    - `core/crossbar.py` has the pass rule, and `records.py` the plane framing (`planePort`, `planeWords`);
    - `stages.Repack` is dropped;
    - the models of every module drop `BUF` and are `model-only`;
    - the case writers write plane words; `nOcFloor` is frozen at its 40-bit form;
    - `checkEquivalence` takes the tile rule from the reference's manifest;
    - `check_head_params` and `vtr/smoke.py` drop `BUF` from their key lists;
    - the `vtr_dse` self-test pins the predicted 593 blocks.
  - **Tests**, each with a hand-written closed form instead of the v2 kernels' 40-bit timing (the kernels stay value
    witnesses):
    - F2 10/10 + isolation (`work/f2/bitplane_p2/`): crossbar 258 cases and 5/5 mutants; GEMM 160 cases and 3/3;
      DIMM 243 GATE 1 cases, 35 closed forms, 11/11 mutants and the memories against Yosys (§6 by hand reproduces all
      8 Yosys pins with the 40-bit $A_{GRP}$); softmax 210 GATE 1 cases, 466 closed forms, 19/19 mutants;
      accumulator 290 GATE 1 cases, 40 closed forms, 14/14 mutants;
    - FC 48/48 rows: energy and area equal to v2, the cycles equal to 18 + $L_W$;
    - trace: the head pins 3,818 and 12,481 (the 40-bit pass gave 7,752 and 24,395);
    - core: 101 plane-framing checks.
  - **By-design diff** against `ref_2026-10-18` (`work/bitplane/by_design_diff.txt`; 120 reports):
    - 0 unexpected differences: passes, CLB operations and crossbars are equal everywhere;
    - what moved: the cycles; the softmax and accumulator FIFO and memory bytes (the 40-bit padding goes, the 13-bit
      values take 2 lanes); the memory inventories (the DIMMs at $I \ge 128$, the softmax, the accumulator);
    - energy: $e_{total}$ +0.000 to +0.020 %, $e_{mem}$ +0.0 to +2.6 %.
  - **Reference:** `freezeReference.py` → `work/equivalence/ref_2026-10-22` (80 reports, the row-parallel tiles, 626
    files). `checkEquivalence` defaults to it: ALL EQUAL.
  - **Corpora:** `work/corpus/bitplane/{dimm_64x64 16, softmax_64x64 18, softmax_bringup 5, softmax_rc 1, acc_64x64 19,
    acc_bringup 5, head_64x64 6, head_bringup 5}`, every case GATE-1-certified. They are byte-identical to the
    reference's copies.
  - **Static gates:**
    - `copies` 48/48 (no copied file edited); `check_twins` and `lint_rtl` pass (the RTL is unchanged);
    - `check_head_params`: 48 mismatches, all `u_ctrl.LOADX` (RTL 26/52, model 8), by design until the RTL pass;
    - `vtr_dse --self-test` passes;
    - by design until the DSE rows are regenerated (Needs you 26 b): `check_energy` (192 differences in `e_mem`,
      `e_sm`, `e_acc`, `e_total`), and the `config_table` and `stage_analysis` self-tests (40-bit closed forms and
      cycles).
  - **Cycles of the 48 builds:** attention 1.74–8.15× fewer (median 3.13×), FC 2.35–8.74× (median 4.50×)
    (`work/bitplane/cycles_48.csv`).
  - **Findings for C2:** Needs you 26 (c)–(e), (g).
- 2026-10-23: **the bit-plane RTL, stage 1** (plan `woolly-growing-moler`; restore point `8acf73c`).
  - **Forked copied files** (your go, 2026-10-23; each moved to `FORKED` in `tools/copies.py`; the v2 start points):
    `ip/xbar/rtl/sim/dpe_nldpe.v` (`edf3b95c596d26f2ca9a72204e51f342f9ab5e1b379a6ac4d86749a7314e59f0`),
    `ip/xbar/rtl/vtr/dpe_blackbox.v` (`e646a116b1bf69e84006347008e8a6dbfa90967e8f2df1e31b57c8580662d6d3`),
    `ip/gemm/tb/tb_gemm_top.v` (`f61506ef1339cfd197dfc2778d55ae2f923a499f5192ea384de076a87fa93b46`),
    `tools/twin_baseline/gemm.diff` (`c3633111ce4bab3215c88d96c78ad5e0ac5bf76c6b641f9282839f0532e1f64e`). Retired
    (still on disk until `tools/cleanup_bitplane.sh --go`): the crossbar's 40-bit test, the GEMM's v2 scripts.
  - **RTL** (both twins per module; each against its spec, the timing of every named latency):
    - crossbar: one plane register, the shift-add, the ACAM at MSB + 1, the C-bit drain, the sticky `err`;
    - GEMM: the tiles fed by the act planes, a registered bit-serial mod-256 tree, the output register;
    - DIMM: plane-wise stagers, $A_{GRP} = \min(8, X_S')$, the window stager through each A memory's own port (a
      port table per phase), the bit-serial feed from shift registers, the per-plane popcount trees, the root
      accumulators with the $-255\,n_{neg}$ preload, NARROW, the output plane buffer;
    - online softmax: plane FIFOs and a double corner-turn, $Q_W$-byte store words, the EXP feeds with a double
      corner-turn (one burst per window), the per-plane row sums, the carry's plane register and plane-wise tables,
      E6 / E7 plane windows;
    - accumulator: jobs decided `PRE` before the leader (one pass period apart), the LOG feed's corner-turns A and
      B, the EXP feeds' bit-serial sums with clamp flags, the plane-word slot memories, the O8 hold, E9;
    - head: `x_d` = $P_{proj} V \cdot ROWS_X$, `o_d` = $N_{OC} I$, `LOADX` = 8.
  - **Harness:** the GEMM's GATE-2 corpus (`ip/gemm/gen_cases.py`, 18 cases at 64×64, GATE 1 against the oracle,
    `work/corpus/bitplane/gemm_64x64`) and runner (`ip/gemm/tb/run_gemm_gate2.py`); the DIMM, softmax, accumulator
    and head testbenches follow the plane framing. `rtl_gate2` fails a compile on a port-width warning.
  - **Tool fix:** `lint_rtl` stripped everything between two `always @(*)` blocks as if it were an attribute, so that
    code was never linted; fixed, with a self-test case. The whole tree lints clean.
  - **Gates:** see Status. GATE 2 has not run (stage 3, after the smoke).
- 2026-10-23: **the bit-plane RTL, stages 2, 3 and 3b** (plan `woolly-growing-moler`).
  - **Stage 2, the flow:**
    - `vtr/gen_arch.py`: the tile's input is R data pins (`equivalent="full"`) and 7 control pins (`none`), with
      wc-level directs; `vtr/arch_rowpar/` regenerated; `--check` catches 11/11 planted faults.
    - `vtr/smoke.py`: `WIDE` = 2048 (no wrapper logic on any DSE build), `vtr/arch_rowpar/`, `arch_for` asserts the
      XML's data pins (R, C), a `gemm` module.
    - `dse/vtr_dse.py`: the 32 FC builds (`FcBuild`, P29 extents; elaboration: `dpe` = V·H, no memory), the arch XML's
      sha256 in the build key, the new tables `dse/results/attn_vtr_bitplane.csv` and `fc_vtr_bitplane.csv` (the
      40-bit ones stay), the self-test over 80 builds.
  - **Stage 2, elaboration of the 80 builds:** 80/80 OK. Crossbars and Yosys's memory lists equal the simulator's on
    every build, no `dpe` port is resized, and the only warnings are Yosys's pre-`proc` notes, as on the 40-bit builds
    (`work/dse/elab80_stdout.log`).
  - **Stage 2, the smoke:** `vtr_dse.py --build BERT-Tiny@256x128 --seeds 11`, started 02:47
    (`work/dse/smoke_bert_tiny_256x128.log`; status every 90 min in `work/dse/vtr_dse_status.log`).
  - **Stage 3, GATE 2 at 64×64** (`work/gate2/`, driver `work/gate2/run_all_gate2.sh`): GEMM 18/18; DIMM 16/16;
    online softmax 18/18, `sm_rc_128x64` 1/1, bring-up 5/5; accumulator 19/19, bring-up 5/5; head bring-up 5/5 and
    corpus 6/6 (`H_n128_d64` takes 1.8 h).
    - **RTL bug, fixed:** with $SO > LN$ the accumulator's $O_8$ plane $b$ reads hold plane $b - SHL$, which the next
      window's EXP drain rewrites from $d_s + 10$ (`acc_so_gt_ln` failed on planes 3–7). Both twins now take a copy of
      the hold at $d_s + 8$ when $SHL > 0$ (`acc_spec.md` §10 item 9). The head has $SO = LN$: no copy and no netlist
      change. The accumulator corpus and the head bring-up pass on the fixed RTL.
    - **Testbench fix:** `tb_dimm_tile_top.v` held the `TRANS_B` = 0 B credit at $2 B_{CH}$; the spec's is $4 B_{CH}$
      (§10 item 6, 2026-10-15). The six PV cases' events and cycles already equalled the model's.
    - After GATE 2: the five models (GEMM, DIMM, online softmax, accumulator, controller) are `rtl-pinned`; the
      reference `work/equivalence/ref_2026-10-23` differs from `ref_2026-10-22` only in those basis fields (rows and
      corpora byte-identical); `checkEquivalence` defaults to it. `testDimmTile`'s Yosys memory pins come from the
      bit-plane elaborations (12 instances: spec §6 == Yosys == the model).
    - One F2 run lost the DIMM test silently (no output, no probe record) while GATE 2 ran; the rerun and every later
      run passed. No out-of-memory kill was found.
  - **Stage 3b, the projection** (your request, 2026-10-23: Fmax and CLB held, BRAM and DPE counts from the simulator):
    - `dse/projection.py` → `dse/results/projection/{attn,fc}_priced_results.csv` (`rows.py attentionRow` / `fcRow`
      with the held metrics; self-test: today's 80 priced rows from their inputs by the same pricing).
    - `dse/data.py` reads `DSE_RESULTS`; `plot_dse.py` uses `data.RESULTS`, skips the critical-path figure without
      its JSON, and moves a legend that would cover a point. The default run stays byte-identical (JSONs and PNGs).
      `results_page.py`'s two tables take their id; its two pages are byte-identical.
    - `dse/compare_page.py` → `dse/results/compare/dse_compare.html` (published: SyaqHcS817G89Uy7FR5j1N).
    - **What the projection shows [estimates]:** attention cycles fall to 0.17–0.51× (the more the wider the array),
      memory blocks rise (304 → 355 at C = 64, 288 → 468 at 128, 316 → 737 at 256, per-build means), FC rows take
      19–23 cycles (from 51–168) with no memory. Attention's latency-vs-area front grows from 128×64 alone to 128×64,
      256×64, 128×128, 256×128, 256×256; FC's shrinks to 512×256 alone; the ADP plane's front becomes 256×128,
      256×256, 128×128, 512×256, 128×64 (closest 256×128); EDAP's #1 stays 128×64 (attention), 512×256 (FC) and
      256×128 (across).
- 2026-10-23: **the soft-logic trims, options 1–4** (your go, after the source count of the bit-plane RTL).
  - **Why:** flip-flop bits counted from the RTL source at BERT-Tiny 256×128: the head 156k → 381k (×2.44; the flow's
    own Parmys count 150k → 367k DFFs, ×2.45, and 555k → 1.63M cells): QK DIMM 87k → 147k, PV DIMM 51k → 133k,
    accumulator 5.2k → 80.7k (15.5×), softmax 13.8k → 19.7k. The untrimmed smoke spent 7.5 h in ABC on a 202 MB netlist
    (the 40-bit build's was 99 MB) and was stopped at your request, with no result. In the bit-plane model the
    accumulator holds 3–7 % of the head's critical path and the QK DIMM 2.5–3.5 %.
  - **Specs:** `docs/architecture.md` §3.1 value framing for E4 and E8 (neither end is a crossbar); DIMM `SLICE_LAT` 1,
    `SHARED_LAT` $[n_s > 1]$, `OUT_LAT` $10 + [n_s > 1]$, value-word C port (§10 item 10); softmax `RD_LAT` 1, no input
    corner-turn (§10 item 8); accumulator `LOG_GAP` 16, `EXP_GAP` 17, the $o_{part}$ words read at $d + 8 \ldots d + 15$
    straight into the arithmetic, `p_cr` at $d + 2P$ (§10 item 10); `top/spec.md`.
  - **Models:** `records.valuePort` / `valueWords`; `dimmTile` (the drain latencies, the C port), `softmaxOnline`
    (`RD_LAT`, the s port), `softmaxAccumulator` (the gaps, the late $o_{part}$ reads, the p port); the tests' closed
    forms, rule terms (the gap now binds where the leader term did) and mutants; `testTrace` pins 3784 and 12189. F2
    10/10. Over the 48 builds the cycles move −2.4 % to +5.5 % (median −0.04 %; BERT-Tiny at C = 128 +5.5 %, the slower
    accumulator); energy, counts and memories are unchanged, FC too.
  - **Corpora:** `work/corpus/trim/` (DIMM 16, softmax 18 + 1 + 5, accumulator 19 + 5, head 5 + 6), GATE 1 on every case.
  - **RTL** (both twins; `check_twins`, lint, `check_head_params` 48/48, `copies` all pass):
    - DIMM: the sign XOR feeds the slice's count tree directly; `dimm_ptree` sums each element's terms as a balanced
      tree in a function and registers the result once; the output buffer shifts value words. A first version built the
      trees as continuous assigns into one shared wire vector: the same netlist, but Icarus re-woke every adder on every
      change (DIMM cases > 25 min instead of seconds), so it was replaced before GATE 2 completed.
    - Softmax: the input stage is the FIFO's registered read (the corner-turn is gone).
    - Accumulator: corner-turn A holds $e$ and $so$ only (one buffer), B and the EXP hold are single buffers (so the LOG
      arithmetic exists once), the FIFOs pop at $d + 8 \ldots d + 15$ into the arithmetic, `p_cr` after the last pop,
      the cooldowns 15 and 16 (5-bit counters).
  - **GATE 2** (`work/gate2_trim/`, `work/gate2_trim2/`), every case passes: softmax 18/18 + 1/1 + 5/5, accumulator
    19/19 + 5/5, DIMM 16/16, head bring-up 5/5 and corpus 6/6 (`H_n128_d64` simulates in 49 min, was 1.8 h). The new
    equivalence reference `work/equivalence/ref_2026-10-23_trim` (checkEquivalence's default; ALL EQUAL), F2 10/10.
  - **VTR:** the final RTL elaborates 80/80 (crossbars and memory lists == the simulator's;
    `work/dse/trim2_{attn,fc}_elab.csv`). The smoke (BERT-Tiny 256×128, seed 11, started 10:47,
    `work/dse/smoke_trim_bert_tiny_256x128.log`): elaboration 278/278 crossbars and 78/78 memories; the netlist into
    ABC is 181 MB (was 202 MB untrimmed, 99 MB 40-bit): 236k DFFs (367k; 150k), 1.39M cells (1.63M; 555k). The
    combinational gates barely moved (AND/OR/XOR 495k, was 506k): the DIMM feeds' bit-serial adders and the per-plane
    sign XORs dominate them.
- 2026-10-23 (evening): **The DIMM revision** (your go: "optimize the DIMM logics so it is structurally simpler";
  rule C for the feed; $N_E = d$; "drop the equivalent full and rerun only the VTR smokes").
  - **Why:** the trimmed 256×128 smoke was stopped at your request after 1 h 16 min in ABC (12–32 h expected
    [estimate]); the flow's own statistics of the QK DIMM alone at 64×64 read 336k cells (64k FF, 123k MUX, 44k AND,
    23k OR, 43k XOR, 35k hard-adder bits): the $I$ bit-serial adders per crossbar were about 35 % of the gates ABC
    sees. The traced critical paths of the 48 builds (`dse/results/critical_path.json`): GEMMs median 56 % of $T$
    (largest in 42 of 48), softmax 30 % (largest in 6), PV DIMM 10 %, accumulator 3.4 %, QK DIMM 0.9 % (max 14.5 %);
    by kind 54 % crossbar loading. The model on the 48 builds: $N_E = d$ costs +0.7–7.1 % cycles (median +2.0 %), energy
    unchanged, $d$ fewer crossbars; every $N_{EP} < 2d$ overruns the P stream (the PV farm is rate-matched to the
    softmax's 2 EXP crossbars: 2 P windows per pass period = 128 crossbars × 128 products).
  - **Design (ip/dimm/spec.md §4, §10 item 11; architecture.md §4.4; experiment.md §4.2; top/spec.md; xbar spec §1):**
    where $R \ge 2I$ the EXP crossbar's weights are the identity stacked twice (rows $r$ and $I + r$ to column $r$,
    $2I$ rows in use) and the row sum is the add (EXP has period 256 in $y$: checked over all 65,536 byte pairs); on a
    square array the adders stay (`generate`). The crossbar's protocol (a full plane per cycle, 8 gapless planes)
    fixes one bit producer per lane per burst cycle, so adders cannot be shared between lanes (an 8-plane hold costs
    more) nor usefully between crossbars (= fewer crossbars at full rate). The B word loads once per job and rotates
    per byte; the drain input is $(e \wedge d_{on}) \oplus s_A \oplus s_B$ with the signs captured at the MSB plane; the
    root accumulates in right-shift form ($u \leftarrow 2 n_{neg}$, then $\lfloor u/2 \rfloor + \mathrm{POP}_b$, $-2 n_{neg}$
    at plane 7; the finished bit into a 7-bit register; checked on 80,000 random count sets). Values and every latency
    unchanged; EXP passes use $2I$ rows (energy) and the pairing adds leave the CLB count where $X_{ADD}$.
  - **Model and tests:** `dimmTile.py` (`XADD`, `stackedIdentity`, the feed, the counts), `attentionHead.py` ($N_E$
    default $d$), `testDimmTile.py` (`xadd` checks, a mutant: the second identity block removed → GATE 1 fails; 243
    GATE-1 cases cover both branches), `testTrace.py` pins 3920 / 12554 (were 3784 / 12189), `check_head_params.py`
    defaults, `vtr_dse.py` self-test pins (214 crossbars, 554 blocks at 128×128). F2 10/10. Reference
    `work/equivalence/ref_2026-10-23_qkd` (ALL EQUAL; `checkEquivalence` default).
  - **RTL** (both twins; `check_twins` baseline re-recorded, `lint_rtl` 0, `check_head_params` 48/48, `copies` OK):
    the `g_xadd` / `g_fadd` feed, the B register, `sda` at the MSB plane, the right-shift root. Testbenches preload the
    stacked identity where $R \ge 2I$. `ip/dimm/gen_cases.py --rc 128x64` writes the $X_{ADD}$ corpus
    (`work/corpus/dimm_128x64`); the head corpora regenerated for $N_E = d$ (`work/corpus/qkd/head_{bringup,64x64}`).
  - **Functional checks** (`work/gate2_qkd/`): DIMM 16/16 at 64×64 (172 s) and 16/16 at 128×64 (215 s); head bring-up
    5/5 (574 s), corpus 6/6 (3046 s; `H_n128_d64` 3920 cycles == model).
  - **Smokes at 128×64, seed 11** (`vtr/smoke.py --tag none`; `work/vtr/smoke/*_128x64_none/`). The first runs
    routed and then aborted in VPR's post-route pin fix-up (`post_routing_pb_pin_fixup.cpp:559`, `'1 == cnt'`) on the
    swappable data pins; the data pins are `equivalent="none"` again (decision above; `gen_arch.py`, 9 XMLs,
    `--check` ALL PASS; CLAUDE.md). Then:
    - QK DIMM (64 EXP + 2 LOG): wc 66 = expected, **111.9 MHz**, CLB 6,830, memory 75 (model 72), 17.2 min (Parmys 0.5,
      ABC 13.9, VPR 2.9); netlist 146k cells / 90k gates (was 336k / 235k for the pre-revision QK at 64×64 with 130
      crossbars). Path #1 8.96 ns: the slice leader's `reg_full` → the drain XOR → the 4 hard-adder levels of the
      slice popcount (16 columns per slice) → its register; 8.4 ns of it is wire between the tree's levels.
    - PV DIMM (128 EXP + 1 LOG): wc 129 = expected, **172.6 MHz**, CLB 8,913, memory 224 = model, 17.9 min (0.6 / 6.0 /
      11.2); 166k cells / 83k gates. Path #1 5.82 ns, wire into the one-level popcount.
    - Head (BERT-Tiny): wc 218 = expected, **116.0 MHz**, CLB 17,998, memory 429 (model 442; 73 memories packed of
      75 elaborated), **2 h 5 min** (Parmys 2.3 min, ABC 1 h 46, VPR 16.8 min); netlist 466k cells (111k FF, 191k MUX,
      46k AND, 22k XOR, 13k OR, 18k NOT, 56.5k adder bits), 63 MB. Path #1 8.62 ns: a register → 3 LUTs → 2 muxes → a
      PV B memory's read address (26 blocks per memory), 7.6 ns of it wire. The 40-bit head at 128×64 (2026-10-16,
      3 seeds): 282 crossbars, 132.1 MHz, 12,887 CLB, 400 blocks, synthesis 3.1 h under 36 jobs.
  - **Stage 4 outlook [estimate]:** the head's ABC at $I = 64$ took 1.8 h alone; the per-crossbar logic scales with
    $I$, so the $I = 128$ builds take 3.5–7 h and the twelve $I = 256$ builds 7–28 h each (linear to square scaling);
    the sweep is 1–2 days wall with 36 jobs, set by the $I = 256$ builds. Disk: 1.2 TB free with the 280 GB of 40-bit
    builds in place.
- 2026-10-23 (evening) **Wording and assumptions audit** (you: retire "40-bit" as the name of the previous design;
  every live file refers to the new implementation).
  - **Vocabulary:** the previous design is "pre-bit-plane"; its results are "the previous head (2026-10-16 run)".
    Applied to the current text of CLAUDE.md, README, the docs, the specs, the scripts, the tests and the RTL headers
    (`"40-bit <thing>"` → `"pre-bit-plane <thing>"`); the dated decision rows and this log keep their words. Frozen notes
    on the pre-bit-plane analyses (`docs/mapping_tiling.md`, `attention_stages.md`, `mapping_sensitivity.md`;
    `dse/stage_analysis.py`, `pipelines.py`, `stages_*.py`, `dataflow.py`, `mapping_sensitivity.py`, `plot_stages.py`:
    they model the 5-byte port and $N_E = 2d$; ported after stage 4). `docs/mapping_tiling.md`'s title had a stray
    keystroke before it (fixed). `docs/architecture_page/` (the page of the 2026-10-15 RTL) is frozen as it stands.
  - **Code that still carried the previous assumptions, fixed:** `vtr/smoke.py`'s module points are derived from
    `headParams` at 64×64, 128×64 and 128×128 (the softmax point had `S_CH` = 2 and the DIMM points $N_E = 2d$);
    `area.memModes` reads `vtr/arch_rowpar/` (the live XMLs, 64×64 included) instead of v2's `vtr/arch/`;
    `rows.attentionRow` takes the mapping (`nE`), and `dse/attn_rows.py`, `config_table.py`, `breakdown.py` pass
    $N_E = 2d$ explicitly, the mapping of the VTR rows they price, now that `headParams` defaults to $d$ (stage 5
    drops it). Gates after the change: `check_twins`, `lint_rtl`, `copies`, `gen_arch --check`, `check_head_params`,
    F2 10/10, `vtr_dse --self-test`: all pass; every smoke point elaborates to the model's crossbar count.
  - **Left as decided or frozen:** the energy model's pass-traffic term still counts 40-bit port words
    (`nl_dpe.json` `port_width_bits`, a locked copy; the prices are frozen: your call whether to re-price per plane);
    `nOcFloor` is held at its pre-bit-plane form (decision of 2026-10-22); v2's kernels and oracles (value witnesses);
    the retired files on `tools/cleanup_bitplane.sh`'s list; the generated pages under `dse/results/` (regenerated at
    stage 5; `compare/dse_compare.html` regenerated now with the new labels, the artifact not republished).
  - **A mistake, undone:** `run_all.sh` was run to prove byte-identity; it cannot reproduce the published rows (the
    pre-bit-plane model is gone) and overwrote 24 tracked result files, restored from `HEAD` byte-identically
    (`dse/README.md` now says so; Needs you 27 (a''')).
- 2026-10-23 (evening) **The crossbar port priced per bit** (you: "fix the port_width_bits, this is no longer a fixed
  40, but input bits equal to R bits per cycle and output bits equal to C bits per cycle"). `nl_dpe.json`'s compute tile
  gets `port` (in R bits, out C bits, P planes per pass, 0.0012375 pJ per bit) in place of `port_width_bits` 40 and leaves
  the copy lock (decision row); `Platform` carries `portInBits`, `portOutBits`, `portWordsPerPass`, `portEnergyPjPerBit`
  (a fixed-width `port_width_bits` config, azure_lily.json, still loads); `prices.passPortWords`, `passPortBits`,
  `passTrafficEnergyPj` = bits moved × the price per bit; `dse/check_energy.py`'s independent formula follows;
  `testFcRows` re-derives v2's snapshot (40-bit words) with the re-pricing. F2 10/10, equivalence ALL EQUAL (the
  re-priced columns are skipped by design), `copies` 38 verbatim + 39 forked. Effect on the 48 builds: e_total −0.07 %
  to −0.14 %. `ip/xbar/spec.md` §6 and `experiment.md` §5's energy row state the rule. `check_energy.py`'s table check
  fails until stage 5 regenerates the tables (Needs you 27 (a'''')). `nOcFloor` stays held (your call: mapping-derived).
- 2026-10-23 21:26 **Stage 4 launched: the DSE VTR sweep of the 90 builds** (you: `python3 v3/dse/vtr_dse.py --seeds
  11,13,17 --jobs 48` at 21:23:43, then "I just launched. do a background watcher"). Your command ran in the
  terminal's foreground (the `!` prefix) and ended with the interrupt: its 48 elaboration processes died with it, no
  verdict written (the driver's resume rule re-runs an unfinished step in its folder). Before it, `cleanup_workdir.sh
  --go` had run (the previous run's 248 folders and the stopped smokes are gone; 1.5 TB free). Relaunched at 21:26:45
  with the same arguments in its own session (`setsid nohup`, stdout appended to `work/dse/vtr_dse_full.out`): driver
  pid 3407780 (`work/dse/vtr_dse.pid`; 48 workers, the memory gate, 48 GiB per process, no timeout). Watcher
  `dse/dse_watch.py --pid 3407780 --every 90`, pid 3408988 (`work/dse/dse_watch.pid`; a first watcher pointed at the
  launch shell's pid was stopped by its pid), reports to `work/dse/vtr_dse_status.log`. Results:
  `dse/results/attn_vtr_results.csv` and `fc_vtr_results.csv` in place, folders `work/vtr/dse/<build>_<hash12>/`. To
  stop: kill the driver by its pid, then its tools (pids in the run log); to resume: the same command. Elaboration of
  the 90 builds: **90 / 90 OK** (21:27:51–21:36:19; every build's crossbar count and memory list equal the simulator's; the slowest,
  ViT-B/16@256×256, 574 s and 2.3 GiB; the FC builds have 0 memories and $V \cdot H$ crossbars). The first synthesis,
  ViT-B/16@256×256, started 21:36:19 (pid 3413109); the syntheses go largest first, 60 s apart.
- 2026-10-23 23:10 **so at $W = 1$ is a register; the two failed builds re-run** (you: "seems like every DSE run is
  currently stuck at ABC stage", then "lets just fix it and rerun the JetFormer two failing case only"). The sweep was
  not stuck: at 22:26, 37 ABCs at 100 % CPU, 5 Parmys, 1 VPR; JetFormer-JetClass@256×64 done (Parmys 1.5 min, ABC
  18 min, VPR seed 11 7.8 min: 117.9 MHz, 5,594 CLB, memory 77 vs the model's 87, wc 62/62); the 36 FC builds queue
  last (largest first by memory bits; they have none). The watcher's ABC fit, scaled by the measured ×2.54 under
  37-wide concurrency, puts the 256×256 heads' ABCs (210 MB netlists) at 10-25 ~22:00 [estimate]. **Two real
  failures** at 22:02 / 22:08: JetFormer-150P@256×256 and @512×256, Parmys exit 134, `partial_map.cc:258` "Partial map:
  node should have been converted to softer version" after 332 / 352 s. Cause (from the elaborations of all 90
  builds): only these two have a depth-1 memory, `u_acc.g_x[k].so_mem` of size 1 × 256 (S = D = 32, I = 256: P_OC = 4,
  N_OC = 4, so W = 1); Parmys's own count before the abort is 35 logical memories of the 39 elaborated. The three
  JetFormer-150P builds at I = 128 have W = 2 and pass. Fix, RTL only, both twins of `softmax_online_acc.v`: a
  generate branch `g_so1` (W = 1: one I-bit register `so_r`, the same registered read `so_rq` and the same write cycle)
  else `g_som` (W ≥ 2: `so_mem [0:W-1]` as before); the model lists no so memory / memShared at W = 1
  (`softmaxAccumulator.py`), `testSoAtW1` (6 instances: W = 1 at 64×64, the two DSE builds, their W = 2 neighbours,
  W = 8; no depth-1 memory anywhere); `acc_spec.md` §10 item 11 + the so_mem row + §9; `architecture.md` §7;
  `acc_gen_cases.py` gains `acc_w1` (S = D = 16, N_OC = P_CH = 4, NBLK 3, 2 runs) last in the list, so the 19 other
  cases keep their draws (verified byte-identical to `work/corpus/trim/acc_64x64`). Gates: `check_twins` ALL PASS (the
  twin diff unchanged, no baseline update), `lint_rtl` 0 products, `copies` 26 + 39, `check_head_params` 54/54, F2
  10/10, `vtr_dse --self-test` ALL PASS; `checkEquivalence` differed by design in the two builds' acc resources (`1x256`
  × 4 gone), their rows' `mem_*_model` columns and the corpus's extra case → frozen `work/equivalence/ref_2026-10-23_w1`
  (the default; ALL EQUAL). GATE 2 (`run_acc_rtl.py --stimuli work/corpus/w1/acc_64x64 --work work/gate2_w1/acc`):
  20/20 PASS in 58 s, `acc_w1` 44 events and 406 cycles = the model. The head corpus was not re-run: the W ≥ 2
  netlist is unchanged by the proof below. **Proof** (`work/tmp/proof_w1.py`, `proof_cmp.py`): Parmys on
  JetFormer-JetClass@64×64 with the fixed RTL (scratch `work/tmp/proof_w1/`, `PARSER=default`) against the sweep's own
  BLIF: structurally identical (235 inputs, 205 outputs, 17,748 hard blocks, 40,688 latches, the same multiset of
  137,963 LUT covers); byte identity is the wrong test (Yosys's generated names carry counters that shift with any
  source change). Elaboration of the two builds with the fixed RTL: OK, 114/114 crossbars, 35 memories = the
  simulator's. Launch 23:09: `vtr_dse.py --build JetFormer-150P@256x256 --build JetFormer-150P@512x256 --jobs 8
  --csv work/tmp/fix/attn.csv --fc-csv work/tmp/fix/fc.csv --log work/dse/vtr_dse_fix.log`, detached, pid 3471614
  (`work/dse/vtr_dse_fix.pid`), stdout `work/dse/vtr_dse_fix.out`; the first synthesis started 23:09:52. The merge into
  the results CSV after both drivers exit: Needs you 27 (e). Estimate: 10–20 h of ABC per build at I = 256 under the
  sweep's load. Both passed Parmys with the fixed RTL at 23:23 (netlists 112 MB and 95 MB, 0 errors) and are in ABC.
  2026-10-24 19:21 / 19:50: the server's RAM watchdog killed two VPR seeds of the 512×256 heads (Needs you 27 (g)); the
  512×256 heads measure 64k CLB, 833 memory blocks of the model's 869, 87.8 MHz (BERT-Tiny, seed 17), 17.6 GiB and 2.6 h
  per VPR seed; their syntheses took 20–22 h of ABC each. FC-2048x256@512x64 routed on one seed only (27 (f)).
  Restore point `5a4d4a8` (the fix, its tests, the ledger and memory; the sweep's live CSVs left out), pushed by you:
  `origin/main` = `5a4d4a8`. **Results, 2026-10-24 12:39 (the fix driver exited, 0 errors, both `ok`):**
  JetFormer-150P@512×256 synthesis 7 h 58 min (ABC), seeds 96.0 / 88.0 / 88.0 → **90.7 MHz**, 32,266 CLB, memory
  342 vs the model's 387, wc 114/114, VPR 48–62 min per seed at 9.3 GiB; JetFormer-150P@256×256 synthesis 12 h 15 min,
  seeds 88.1 / 86.4 / 82.0 → **85.5 MHz**, 35,054 CLB, memory 344 vs 387, wc 114/114, VPR 59–74 min per seed at
  9.6 GiB. Their rows sit in `work/tmp/fix/attn.csv` until the merge of Needs you 27 (e) after the sweep's driver exits.
- 2026-10-24 21:30 **`dse/dse_resume.py`: the failed and killed stages, found, logged and run again from the files**
  (you: "write a dedicated log and script that capture the killed process and rerun any failed stage using existing
  finished files; if the ABC and Parmys results are already available then just perform the final VPR stage"). `--scan`
  reads every run folder under `work/vtr/dse/` (any hash: the folders of a circuit an RTL edit has since changed are
  covered) and classifies each stage from the files: elab (elab.json), synth (the flow's OK line + the ABC netlist; else
  "ABC missing" when the Parmys netlist is there; else Parmys failed), each seed (OK / killed: "Command terminated by
  signal N" in vpr.out / unroutable / failed / unfinished / running: a live process in the folder / not run); a build's
  newest folder is current, older ones superseded. Every killed, failed, unroutable or unfinished stage of a current
  folder is appended once to the dedicated `work/dse/dse_failures.log` with its evidence; while the sweep's driver is
  alive (`work/dse/vtr_dse.pid`), stages it has not reached are pending, not failures. `--rerun` runs the failed
  stages of the current folders one process at a time: VPR on the ABC netlist (the driver's command, flow.log line, log
  line and CSV row under the folder's hash), ABC alone from the Parmys netlist (`run_vtr_flow.py -start abc -end abc`)
  then the seeds, a whole synthesis only with `--synth`, never an elaboration; unroutable seeds are skipped unless
  `--force` (VPR is deterministic per seed); it waits for `--min-free-gib` (40) and, with `--after-pid`, for the
  driver's exit; a seed folder with a live process is left alone; "recovered" lines go to the failures log. Self-test
  on the driver's fake flow and VPR: ALL PASS (a killed seed and a missing seed run again, the finished one not; a
  superseded folder untouched; an FC build whose ABC was killed: ABC alone then its seeds; an unroutable seed skipped,
  then `--force`; the failures log without duplicates on rescan; the CSV rows; the real tables and logs untouched). The
  real scan at 21:30: 92 folders, 4 events (the two killed seeds, the two unroutable FC seeds), the two pre-fix
  JetFormer-150P folders superseded. Replaces `work/tmp/rerun_seed.py`.
- 2026-10-25 18:30 **The results pipeline runs on the sweep's tables** (you: "what do you mean by stage? after the whole
  VTR results, we just need to invoke the simulator get the latency, energy and area numbers then plot"; right: the
  computation is `run_all.sh`, about a minute; what blocked it were self-checks and prose pinned to the previous run).
  Changes (`work/tmp/patch_stage5_pipeline.py` + edits): `results_page.py` reads `data.RESULTS` (so `DSE_RESULTS` moves
  the whole pipeline to a scratch copy), its memory note is computed (`memory_note`: how many builds VPR packs below /
  above the model, by how many blocks and %), the critical-path reading names the largest kind of wait per config from
  the data instead of asserting "C = 256 is drain-led" with the pre-bit-plane drain / load closed forms, the FC area
  sentence states the configs where R = 512 costs more than R = 256 only when the data says so, the crossbar counts per
  d and the FC pass range come from the rows, the latency paragraph describes the bit-plane pass (one pass per token
  every 10 cycles, 8 planes per window) in place of the ⌈·/5⌉ and ⌈8C/40⌉ forms, the assumptions name the bit-plane
  port, the eyebrow names the sweep; `breakdown.py` drops `stream` / `core_floor` / `stream_max_diff` (the
  projection share stays, from the simulator's events); `config_table.py`'s self-test checks the config order rule
  instead of 8 literals and its FC closed form is the bit-plane pass (load 1, compute 8, drain 1, logic ⌈log₂V⌉ + 1,
  stream 8: T = 19 + ⌈log₂V⌉, gemm spec §5); `data.py`'s docstring; `run_all.sh` honours `DSE_RESULTS` and runs
  `check_energy.py` again; `check_energy.py`'s docstring. Rehearsal on `work/tmp/stage5/results` (a copy of today's
  tables with the two fixed rows merged and the three unfinished 256×256 heads given their 512×256 sibling's metrics,
  marked SCRATCH PLACEHOLDER): `run_all.sh` exit 0, check_energy ALL PASS (54 + 36 rows), config_table self-test 241
  checks, rank self-test 26, both pages written. The rehearsal's fronts are not results (placeholders). Needs you 27
  (a''') and (a'''') are thereby resolved for the sweep's tables: `run_all.sh` is to be run only on complete VTR tables
  (data.py stops on an incomplete priced table) or on a scratch copy via `DSE_RESULTS`.
- 2026-10-26 01:55 **The sweep's driver exited** (52 h 28 min after the launch of 2026-10-23 21:26; `=== wrote ... (90
  builds); 0 error(s); exit 1`, the exit for the recorded failures). The last seeds: BERT-base@256×256 s17 67.0 MHz
  (2 h 50 min), DeiT-T@256×256 s13 74.8 MHz (5 h 01 min), ViT-B/16@256×256 s17 68.5 MHz (5 h 47 min); the 256×256 heads
  measure 68.8–69.4k CLB, 789–832 memory blocks of the model's 830–869, 18.2–18.6 GiB per VPR seed. The watcher's
  final report (status log, 01:55:17): 86 / 90 complete before the merge, 266 / 270 seeds in the run, failures 7 (the
  two superseded Parmys failures, two unroutable FC seeds, three kills). 02:00: the two fixed JetFormer-150P rows merged
  (`vtr_dse.py --build ...`, 10 steps skipped, exit 0): 53 / 54 attention rows with three seeds. The queued
  `dse_resume.py --rerun --after-pid 3407780` (pid 1530014) woke at 01:55:34 and runs BERT-base@256×256 seed 13 again
  (pid 2398516; the last open attention seed). Pricing and evaluation follow its end (your order).
- 2026-10-26 08:20 **The results** (the redo ended 08:11: BERT-base@256×256 s13 72.0 MHz after 6 h 16 min at 18.7 GiB;
  `dse_resume.py --scan`: nothing open but the two unroutable FC seeds and the two superseded folders; the attention
  table 54 / 54 with three seeds, the FC table 35 / 36 + the one-seed build). `bash v3/dse/run_all.sh` (exit 0, about a
  minute): `fc_rows` 36, `attn_rows` 54, `check_energy` ALL PASS (63 boundary cases, every priced row equals the
  formula), `rank`, `breakdown`, `config_table` (self-test ALL PASS, 241 checks on 90 builds), `plot_dse`,
  `results_page` (24,846 bytes; the EDAP page too); `rank --self-test` 26 checks. FC (36 builds): the front is 512×256 alone ($G_A$ 0.16, $G_D$ 0.47, $G_E$ 0.20); by ADP then 512×128 (0.107), 256×256
  (0.123), 512×64 (0.135), 256×128 (0.140), 256×64 (0.191), 128×128 (0.345), 128×64 (0.392), 64×64 (1.0). Every FC build
  is one pass of 19–24 cycles; Fmax runs from 226 MHz (64×64, 60 crossbars) to 414 MHz (512×256, 2), near the crossbar
  block's 450.6 MHz ceiling for the small tilings. Attention (54 builds): the front is 128×64 → 256×64 → 512×64 →
  256×128 → 512×256; by $G_{ADP}$ 128×64 (0.332), 256×64 (0.339), 512×64 (0.358), 64×64 (0.364), then the C = 128
  configs (0.48–0.54) and the C = 256 configs (0.92–1.0) (corrected 2026-10-26 15:30: the figures first written
  here, 0.249 ... 0.75, were $G_A \cdot G_D$, not $G_{ADP}$; the order is the same). The head's cycles fall with I (6.3k at C = 64, 4.3k at 128, 3.3k at
  256) while its area rises with it (14.6k, 26–28.5k, 51–55k CLB) and Fmax falls (103–113, 96–101, 78–82 MHz). Across
  the families (ADP) the front is 512×64 → 256×64 → 128×64 → 512×128 → 512×256; closest to the origin 512×64 (d 0.383)
  and 256×64 (0.390), then 256×128 (0.504) and 128×64 (0.514). Energy: attention $G_E$ 0.76 at 128×64 up to 1.0 at
  256×256; FC 0.19 at 512×128. VPR packs fewer memory blocks than the model on 53 of 54 attention builds (−16 to 0 %).
  Critical path (attention): DPE compute 44–66 % of the cycles; by module the QK farm leads at C = 64 (55–56 %), the
  accumulator at C = 128 (47 %), the projections at C = 256 (50 %); the projections end at 40 % of the cycles (median).
  Files: `dse/results/{attn,fc}_vtr_results.csv` (the sweep's, in place), `{attn,fc}_priced_results.csv`,
  `adp/latency_area.json`, `breakdown.json`, `critical_path.json`, `attn_config_table.md`, the figures and pages under
  `adp/` and `edap/`. Not committed yet (27 (h)).
- 2026-10-26 11:50 **The two pages published** (you: "spawn subagents publishing the two pages as artifacts first"; two
  Opus subagents at max effort). The ADP page updated your artifact of 2026-10-16 in place, the link unchanged:
  https://claude.ai/artifact/KiVh2rqfLT4ifXSiCMxbeR (version 19, the four PNGs byte-identical to the local ones). The EDAP
  page is new: https://claude.ai/artifact/Bav6WbouBVykbYQ2sMhN12 (its title `NL-DPE DSE EDAP View`, set in
  `results_page.py` so the two pages no longer share a title). Both private. The agents read the pages critically and
  found text the pipeline revision had missed, fixed since: the EDAP page's "128 × 64 beats every other config on both
  axes" (now the computed fronts on (G_D, G_E × G_A) per family), "v2's ranking used its own tiles", the figure notes'
  "the v2 FC snapshot" and "5–8 blocks above the simulator's prediction" (`plot_dse.py` `memory_note()` computed from
  the rows), the ADP attention caption's "the smallest area and the lowest latency at once" and "Front config in bold"
  (computed from the front's size); and a plotting bug: the latency-vs-area panels (a) had fixed axes from 0.3, which
  cut off six FC configs including the whole front and three attention configs (the limits now follow the data). The
  pages are republished after the two extra seeds of FC-2048x256@512×64 (decision rows of 2026-10-26).
- 2026-10-26 12:15 **The two extra seeds are unroutable; the pages name the one-seed build** (your decision "route two
  other seeds for this build only"). `dse_resume.py --rerun --only FC-2048x256@512x64 --seeds 19,23 --driver-pid 0
  --min-free-gib 10` (pid 3763703, 11:48–11:59): seed 19 "Routing failed" after 335 s with 25 overused nodes, seed
  23 after 286 s with 13, both "unroutable with a channel width factor of 300", 0.73 GiB. With 13 (43 overused nodes)
  and 17 (28), four of five seeds fail; seed 11 routed after 29 router iterations (290.9 MHz, 94 CLB). The row keeps
  seed 11 alone. Fixes: `vtr_dse.py` `seed_result` names an unroutable seed ("unroutable at channel width 300", not
  "VPR not finished OK") and `seeds_of(b)` (the set, then the seeds beyond it that have a folder) serves `build_row`
  and the resume tool's scan; the fake VPR can print the unroutable line. `dse_resume.py`: the scan covers the seeds
  beyond the set, and a rerun that fails is classified (it had printed "VPR failed: VPR exit 2") and appended to the
  failures log at once (the two seeds had never reached it); self-test step 6 (an unroutable seed beyond the set:
  classified, logged once, scanned, named in the row). `data.py` `seedExceptions()` (the finished builds whose Fmax
  is not the mean of the whole seed set, read from the two VTR tables with the reasons from the notes) and
  `data.py --self-test`; `plot_dse.py` `seed_note(fam)` in a family figure's header and "the routed VTR seeds" on
  panel (c)'s axis where a family has such a build; `results_page.py` `seed_note()` / `seed_lede()` in place of "the
  mean of the three seeds" on both pages. Self-tests ALL PASS: data, dse_resume, vtr_dse, dse_watch
  (`work/tmp/selftests_seed.log`). The real scan appended the two events to `work/dse/dse_failures.log`; the row
  was rewritten (note only). `run_all.sh` exit 0 (`work/tmp/run_all_seed.log`), check_energy ALL PASS; changed:
  the two pages and `edap/dse_fc.png`, the rest byte-identical. Republished: ADP version 21, EDAP version 3. Also
  moved back: the restore-point paragraph of the 2026-10-23 23:10 entry, which the 11:50 entry had displaced.
  Patches: `work/tmp/patch_seed_note.py`, `patch_ledger_seeds.py`.
- 2026-10-26 14:50 **FC-2048x256@512×64: 15 more seeds in parallel, three counted** (you: "we can do them in
  parallel ... spawn all the primes seeds and collect the fastest 3 seeds results"; asked before the results which
  three count: "11 + first 2 to finish"). Why this build alone fails, as far as VPR's reports show (12:40, 27 (f)):
  its circuit is the template's; the routing jams along towers of 6–7 of the 2 × 9 tiles in one column. Launcher
  `work/tmp/par_seeds.py` (dse_resume's seed step per thread; the CSV and the failures log under one lock), the 15
  primes 29–89 at once, 14:20:47–14:37:20, 0.73 GiB each: 5 routed, 10 unroutable (all 10 in the failures log). The
  first pid recorded was the launching shell (`pgrep -f` matched its command line): corrected to 3991547 and the
  wait re-armed (memory.md pitfall). Code: `vtr_dse.SEED_PICK` (name -> (seeds, rule)) makes `build_row` count the
  picked seeds only and note the other routed ones "routed, not counted: <rule>"; the figure header shortens long
  seed lists to counts and says "seeds 11, 31, 47" ("seed 11 alone" for one); panel (c)'s axis says "the counted
  VTR seeds"; the EDAP lede "the mean of the three VTR seeds on every build but one, whose seeds are named in the
  notes". Tests: dse_resume self-test step 7 (without a pick every routed seed counts; with one only the picked, the
  others noted), data.py's self-test with a "routed, not counted" reason (its first run failed on the test's own
  unquoted comma in a hand-written CSV note; the real writer quotes it): data, dse_resume, vtr_dse, dse_watch ALL
  PASS (`work/tmp/selftests_pick.log`). Row: seeds 11;31;47, 272.373 MHz; `run_all.sh` exit 0, check_energy ALL
  PASS; changed: the FC priced rows, rankings (FC, cross), latency_area.json, breakdown.json, the FC and cross
  figures, both pages; attention outputs byte-identical. Scores: 512×64 FC $G_D$ 0.5601 → 0.5694, FC ADP 0.1353 →
  0.1376, cross distance 0.3827 → 0.3835, FC EDAP 0.0312 → 0.0317; every order and front unchanged. Republished:
  ADP version 22, EDAP version 4. Patches: `work/tmp/patch_seed_pick.py`, `patch_ledger_pick.py`.
- 2026-10-26 15:40 **`experiment.md` §8–9 written on the results; committed `a4cca72`** (you: "write the experiment
  and commit changes"). §8: the FC, attention and cross-family tables from `latency_area.json` and the EDAP rankings,
  the comparison with the 2026-10-22 and 2026-10-16 runs; §9: architecture, area, latency (with the critical path),
  energy, the assumptions (item 7: the 512×64 tile's pins and the FC seed pick); the status lines of §2.1, §3.1,
  §4.4, §5 and §6 (the run's record). Every number re-read from `dse/results/` (`work/tmp/writeup_numbers.txt`).
  Found while writing: the attention "ADP" figures of the 08:20 entries (0.249, 0.255, 0.269, 0.273; 0.36–0.40;
  0.69–0.75) were $G_A \cdot G_D$; $G_{ADP}$, the geometric mean of the per-workload ADP scores, is 0.332, 0.339,
  0.358, 0.364; 0.48–0.54; 0.92–1.0 (the same order; FC's agree, 64×64 being the worst in both). Corrected here,
  in CLAUDE.md and in the memories; the pages always printed $G_{ADP}$. Commit `a4cca72`: 43 tracked files and
  `dse/dse_resume.py` (the strays `arch.info`, `rtl_flow/CLAUDE.md` left out). Patch `work/tmp/patch_experiment.py`.
- 2026-10-26 19:55 **The ADP page explains each family's front; republished, version 23** (you: "can you bake this
  explanation to the NL-DPE crossbar DPE page?"). `dse/results_page.py` adds two readings:
  - **FC, under its table.** Every build is one pass of 19–24 cycles, so the latency differs mostly through Fmax.
    Across the configs the mean cycles vary by 14 % and the mean Fmax by 83 %, from 226 MHz at 64×64 to 414 MHz at
    512×256. The fewer, larger tiles also take less area.
  - **Attention, under its table.** A table of the configs by window width $I = C$: cycles 6.3k / 4.3k / 3.3k, CLBs
    14.6–15.2k / 26.2–28.5k / 50.9–55.2k, Fmax 103–113 / 96–101 / 78–82 MHz, plus the $G_D$, $G_A$ and $G_{ADP}$
    ranges. Its reading: the CLBs grow ×1.8, then ×2.0, and Fmax falls, so by $G_{ADP}$ every $C = 64$ config beats
    every other config, with 128×64 first (0.332). That conclusion is printed only when the widths' $G_{ADP}$ ranges
    are disjoint and ordered (`narrow_leads`).
  - Every number comes from `breakdown.json`, `latency_area.json` and the priced FC rows.
  - Fixed on the way, in "Why attention and FC differ": two pre-bit-plane sentences, "at the cost of longer passes"
    and "A larger array adds ... soft logic, but no useful work" (now the wording of experiment.md §9's "In short").
    Also "1 to 64 tiles per build", which is 1 to 128 since 64×64 joined and is now computed from the rows.
  - New `results_page.py --self-test` (span, narrow_leads on adversarial inputs): ALL PASS. The EDAP page is
    byte-identical, and the figures are unchanged and were not re-sent. Not committed.
- 2026-10-27 **simulator-v2 gets the crossbar tile; the buffers are counted in bits** (you: "edits the simulator-v2
  first, change the .json and core.py accordingly"). Your decisions of the day:
  - no DAC in area or energy ("very small ... ignorable");
  - one buffer entry is 8 bits (the NL-DPE paper);
  - the input buffer holds one plane (R bits), and the output buffer the C outputs of P bits.

  The changes:
  - **JSONs.** `nl_dpe.json` and `azure_lily.json` price the buffers per bit: 1.38359375 / 8 = 0.17294921875 µm².
    `buffer_size` is gone. The `footprint` block in `nl_dpe.json` loses its unused `cell_mwta`, since `core.py` has
    `TILE_MWTA`.
  - **`core.py`.**
    - Buffer units are `input_bit` (R) and `output_bit` (C × P), and the `buf_size` argument is gone.
    - `footprint` is optional, so `azure_lily` loads again; it raised `KeyError` and stopped `python core.py`.
    - `tile_shape` takes the larger pin side for the height, and logic + COFFE's local crossbar for the width.
    - `total_block_area_mwta` is now a plain getter; the unused `_area2tile` is removed.
    - You then removed the two `ValueError` checks from `tile_shape`. Those cases now fail with a `TypeError`.
  - **`testCore.py`.** v3's `Platform` is read from v3's own JSONs, and buffers are compared at 8 bits per entry. A new
    `testTile` covers:
    - the 9 DSE tiles by hand, with 512×128 at 2×9 where v3 has 3×9;
    - the 60-pin and whole-column boundaries, and C > R;
    - stateless getters, and no tile without a footprint or outside COFFE's table.
  - Results: 6 of 7 tests pass. `testProgram` fails as before: `program()` stores int32 weights where the test expects
    int64. Log `work/tmp/simv2_testCore_each_2026-10-27_area.log`.
  - Open in `core.py`, not touched: `CorePass.run` reads `pass_cycles['total']`, which no longer exists (now
    `per_pass` / `interval`), and `per_pass` = 16, where a lone pass takes 18.
- 2026-10-27 **v3 takes the tile logic; the DSE is re-priced** (you: "go ahead with steps 1-3 and the re-price").
  - **Docs first:** `experiment.md` §5.1 (the rule, the table, the one changed tile), three Decisions rows.
  - **Code:**
    - `area.logicAreaUm2`: the cells and ACAM, plus R + C × P buffer bits at the per-entry area / 8, with no DAC.
    - `nl_dpe_tile.json`: `buffer_bits_per_entry` 8 and its source; `dac_um2_per_col` is gone.
    - `testArea.py`: the rule written out; COFFE's `logic_um2` moved by the old buffers and DACs; a row and a column
      step; 512×128 → (2, 9).
    - `checkEquivalence.py` defaults to `ref_2026-10-27_tile`.
    - `results_page.py`'s tile note says 512×128 is priced on its 3 × 9 runs.
    - simulator-v2's `testTile` now asserts v3's tiles and block areas equal its own.
  - **The XMLs:** `gen_arch.py` regenerated all 9. One line each changes, the wc tile's area; 512×128's width also
    goes from 3 to 2 (backup `work/tmp/arch_before_2026-10-27/`).
  - **The re-price:** `run_all.sh`, 31 s, after restoring the `attn_vtr_results.csv` header ("cshape"; see Status).
    The diff against the published results (backup `work/tmp/results_before_2026-10-27/`; log
    `work/tmp/reprice_diff_2026-10-27.log`) is only the 512×128 rows' area columns and what follows from them
    (Status).
  - **Updated:** `experiment.md` §8 (the note, three tables, the cross bullets), §9.2's 512×128 row, §9.6 item 7
    (512×128's 2 × 9 pin density), and `CLAUDE.md`'s tile and results lines.
  - **Gates:** logs in `work/tmp/gates_2026-10-27_tile/`.
  - Not re-run: `mapping_sensitivity.py` and `stage_analysis.py`, which also call `area.footprint`; their outputs
    predate this change.
- 2026-10-27 **No 512×128 re-run; the pages are republished** (you: "lets just reprice the DSE and republish the pages
  with updated results"). Decisions row added.
  - **Wording:** "until a re-run" is gone from `experiment.md` §8 and §9.6, `CLAUDE.md` and the page note
    (`results_page.py` `TILES`). The note now says only that 512×128's builds ran on the 3 × 9 tile.
  - **`run_all.sh` again:** every CSV, JSON and PNG is byte-identical to the first re-price. The PDFs differ only in
    their creation date, and the two pages only in the note.
  - **Published:**
    - ADP version 24, with the 3 figures that changed (the critical-path figure did not);
    - EDAP version 5, with its 4 figures. The tool asked for the published figures to be read first; they were the
      pre-change figures, byte for byte.
- 2026-10-27 **The page's breakdowns: bars × the lowest config, geomean shares for both families, the critical path at
  four stages** (you: "normalize the lowest rather than all to 100%"; "always use geomean"; "we just need the
  granularity of GEMM, QK^T, softmax, PV"). Docs first: `experiment.md` §5 (a "breakdowns" row), the Decisions row,
  `dse/README.md`; then the code:
  - `breakdown.py`: one `summarize` for both families (the geometric mean of each part's share, scaled to 100 %;
    `absent` and `present` where a part is 0 on some shapes); `x_lowest` per config (the $G_A$, $G_E$, $G_D$ ratios
    from `latency_area.json`).
  - `config_table.py`: `STAGE_ORDER` / `STAGE_OF` (ctrl and the sources → GEMM, acc → softmax), `shareSummary` (the
    same geomean rule) for the kinds, modules and stages; the JSON summary carries `stages`, `stages_absent`,
    `stages_present`; the md tables gain the stage columns. Self-test: `shareSummary` on adversarial inputs (equal
    shares, one absent, never present, nothing to scale), the stages' sums and their absent counts recounted from
    the paths; 301 checks.
  - `plot_dse.py`: `split_panel` takes a `scale` (the bar's height) and writes the height above the bar and the
    shares inside; the legend names a part absent on some builds; `critical_path` is one panel, attention by stage.
  - `results_page.py`: the captions, the "Latency breakdown" section with the stage table (latency × lowest, the
    four shares, absent stages starred) and its reading; `absent_note`, `stage_leads`, `stage_absent`.
  - **The zeros, the one consequence of the geomean:** FC's CLB adds are 0 on 12 of 36 builds ($V = 1$: no tree),
    so their geomean is 0 at $R \ge 256$; PV is absent from the critical path on 16 of 54 heads, so its geomean is
    0 at $C \ge 128$. Both are stated on the page with the counts and the share where present. Until 2026-10-27 FC
    used the share of the summed total to avoid exactly this (the 2026-10-17 decision, superseded).
  - `run_all.sh` (31 s): `breakdown.json`, `critical_path.json`, `attn_config_table.md`, the three ADP figures and
    the page changed; every CSV and ranking JSON is byte-identical (`work/tmp/results_published_2026-10-27/` holds
    the previous results). `experiment.md` §9.2 (the table, by script), §9.3 (the stages) and §9.4 (FC's energy
    shares) updated. Republished: ADP version 25, with the three changed figures (the cross-family figure and the
    EDAP page are unchanged).
- 2026-10-27 (night) **simulator-v2: the design draft** (you: "help me design the simulator-v2 ... existing simulator
  is too heavy too complicated and significantly over engineering"): `docs/simulator_v2.md`, no code changed.
  - **The idea:** the head's timing rules of the specs (`ip/*/spec.md` §5, `top/spec.md` §5) are written as memoized
    functions of a unit index (`max(...) + offset`), evaluated directly. `architecture.md` §5.3 guarantees that every
    wait points to an earlier unit, so there is no event engine, no ports, no credit routing. Values stay only in
    `Core.run`. The path is a `Time` carrying its cause, and busy time comes from the service intervals.
  - **Facts behind it:**
    - FC: all 36 rows of `fc_priced_results.csv` equal $10M + 8 + \lceil\log_2 V\rceil + 1$.
    - v3/simulator is 3,868 lines without tests. Most of it serves GATE 1/2 (values, event lines, contracts,
      structure), not the DSE.
    - The repo's only head closed form (pre-bit-plane) ran 12 % / 17 % low, and the fronts are 0.2–2 % apart. So the
      draft asks for $T$ equal to v3's on every build.
  - **Your `testCore.py` today:** 6 of 7 pass; `testProgram` fails (int32 weights), as before. Log
    `work/tmp/simv2_design/testCore.log`.
  - Decisions D1–D6 wait for you (Needs you 29).
  - **2026-10-28: the premise is superseded.** You want generality (larger workloads, other operators) and ease of use
    over exactness, with 10–15 % on cycles accepted (Decisions). The draft's exact-rules design is set aside, and
    the form is open (Needs you 29).
- 2026-10-28 **The page tables the crossbar tile step by step** (you: "bake this table into the NL-DPE crossbar DSE
  page. put it before the ranking"). `results_page.py` `tile_steps` / `tile_section`, from `area.py`: per config the
  logic alone, plus COFFE's local crossbar (the XML's block area), then whole columns of the pin-set height, in CLB
  tiles with $H \times W$ and the growth over the logic. The local crossbar is 2.0–44.5 % of the logic and changes one
  shape (512×64, 9 × 1 → 9 × 2 as $H \times W$); the final tile is +5 % (256×256) to +147 % (512×64) over the logic.
  All 9 XMLs carry the same $H \times W$ and block area as `area.py` (`work/tmp/tile_progression_2026-10-28.log`).
  `TILES` now names 512×128's change in columns ("3 columns of 9 rows to 2"), not as "3 × 9". Self-test ALL PASS; only
  the two pages' text changed (the EDAP page in that note only). Republished: ADP version 28 (the EDAP page is not
  republished).
- 2026-10-28 **The cross-family score $g$** (you: "add this table to the page and simply explain how does the score /
  ranking calculated"; the issue: "the gap is 13x in FC vs only 3x in attention"). Per family $G_{ADP}$ ÷ the family's
  best, then $g$ = the geometric mean of the two (`experiment.md` §5 and §8.3; `results_page.py` `geo_rows` /
  `geo_table`, tabled below the cross-family figure with how it is computed and why $d$ differs). $d$ divides each
  family by its worst config (FC 13× its best, attention 3×), so it weighs attention about 4.4× FC. $g$ ranks 512×128
  first (1.28), then 512×64 (1.39) and 256×64 (1.60); the front is unchanged and does not depend on either. Self-test
  ALL PASS (scale invariance, ties, the first on the front, no config, a zero $G$); only the cross section of the
  page changed. Republished: ADP version 29. `rank.py`, the figure and the published $d$ order are unchanged.
  - **Simplified the same day** (you: "why cannot just do geomean of the ADP score and rank them?" ... "lets just do
    this"): $g = \sqrt{G_{ADP}^{FC} G_{ADP}^{ATT}}$ on the page's own scores, no "× its best" (the same order: the
    two differ by one constant). The page adds the FC weight at which the first pick flips (`flip_weight`): 512×128
    while FC weighs more than 40.2 %, 512×64 below; over the 10 workloads (FC 4/10) they tie, 0.2446 and 0.2442.
    Self-test ALL PASS (the flip weight ties the pair, each side of it, symmetry, a dominating pair, a tie in one
    family). Republished: ADP version 30.
- 2026-11-02 **The old design's FC breakdown: `dse/fc_breakdown.py`** (you: "write a script inside the v3/dse/ to
  compute this breakdown and print the table in markdown format in terminal"; step 1 of the old-port against new-port
  comparison, scratch in `work/tmp/port_compare/`). For the 40-bit port (the pre-bit-plane RTL on the old tiles), per
  FC build the area split (crossbar tiles / CLBs / memory blocks: VPR's counts in `fc_priced_results.csv` at
  `5287081`) and the latency split of the critical path (load / fire / drain / reduction: the old simulator's traces
  in `critical_path.json` at `958ce53`), in %, as a markdown table. All 48 old builds match the closed form load
  $\lceil 8\,\mathrm{rows}/40 \rceil$ + fire 10 + drain $\lceil 8\,\mathrm{cols}/40 \rceil$ + reduction
  $\lceil \log_2 V \rceil + 1$. At 128×64 the tiles are 89–97 % of the area and load + drain 72–77 % of the cycles; at
  512×256, 91–96 % and 90–93 %. The one memory block of every $V > 1$ build is the GEMM's adder tree (2026-10-15), so
  the old CLB share leaves the tree out. Self-test ALL PASS (36 checks). Not committed. Since the layout below it
  reads `results/old/` instead of git.
- 2026-11-02 **The results layout: `results/new/` and `results/old/`** (Decisions 2026-11-02; you: "name them
  explicitly old and new. especially the csv files").
  - `results/old/`: the four old tables and the old critical path, written from git by `data.py --extract-old`
    (5 / 5 equal to their sources), with a README of their provenance. `results/new/`: the four live tables, copied
    byte-identical. `data.py` gets `tablePath`, `HOME`, `OLD_SOURCES`, `oldArchive`, `--check-old`, `--extract-old`
    and a self-test of the layout (the names, unknown tables and designs, a missing / written / changed old file,
    `seedExceptions` never reading `old/`). Repointed: `vtr_dse.py` (writes `new/` under the repository's folder),
    `run_all.sh`, `fc_rows.py` / `attn_rows.py` / `rank.py` / `check_energy.py` / `simulator/platform/rows.py`
    (docstrings), `results_page.py` and `stages_brief.py` (the data line; the brief reads `new/`, still frozen),
    `fc_breakdown.py` (reads `old/`), a comment in `tools/copies.py`; the docs (`dse/README.md`, `v3/README.md`,
    `PLAN.md`, `experiment.md`, `simulator/README.md`, `simulator/tests/ref/README.md`, `CLAUDE.md`).
  - Check: `run_all.sh` on a scratch copy before and after (`work/tmp/layout_2026-11-02/`): every output equal (the
    PDFs once their creation date is masked) but the EDAP page's data line, which names the new paths; the new priced
    tables equal the old-path ones byte for byte. Then the real run: only the EDAP page changed. Self-tests ALL PASS:
    data, fc_breakdown (36), rank (26), breakdown (66), results_page, config_table (301 on 90 builds), vtr_dse (fake
    tools), dse_watch, dse_resume; copies 26/26.
  - Yours: `bash v3/tools/cleanup_results_layout.sh` (dry run), then `--go` git-removes the four tables at their old
    paths `results/{attn,fc}_{vtr,priced}_results.csv` (each only if its `new/` copy is byte-identical); then
    `git add v3/dse/results/new v3/dse/results/old` when you commit. The published EDAP page still shows the old data
    line until a republish. Not committed.
- 2026-11-02 **`fc_breakdown.py --old | --new`** (you: "patch it to print the same table for old and new results
  through --old or --new"). The design is a required flag; `--new` reads `results/new/` and the live
  `results/critical_path.json` (`data.py criticalPath(design)`, new, with its self-test). Every new FC build (36)
  matches the new pass's closed form load 1 + fire 9 + drain 8 + reduction $\lceil \log_2 V \rceil + 1$ (plane 0 lands,
  the 8 planes fire as they land, then the ACAM; the 8 output plane words), $T = 19 + \lceil \log_2 V \rceil$. At
  128×64 the new tiles are 39–54 % of the area (CLB 46–61 %, the bit-serial tree) and fire + drain 74–85 % of the
  cycles; at 512×256 the tiles 61–84 %. Self-test ALL PASS (56 checks: both closed forms, both designs' tables, each
  design's tables rejected by the other's closed form, planted faults in both). Not committed.
  - Same day (you: "do a side-by-side: complete table of old and a complete table of new"): `--both` prints the two
    tables side by side in one (old's seven columns, then new's; "—" where a design has no build at the config), and
    `all` picks every config (13 with `--both`: the old 12 and 64×64). `fc_breakdown.py --both all` →
    `work/tmp/port_compare/fc_breakdown_both_2026-11-02.md`. Self-test ALL PASS (66 checks). Later the same day the
    single tables' header groups its columns: "Area breakdown (%)" over DPE / CLB / BRAM, "Latency breakdown (%)"
    over load / fire / drain / reduction (you: "make the DPE, CLB and BRAM has a shared title ..."; 68 checks).
- 2026-11-02 **The page "DSE workload analysis": `dse/workload_page.py`** (your layout, "do exactly as I said").
  Overview: each DSE's crossbar sizes (old R = {128, 256, 512, 1024}, C = {64, 128, 256}; new R = {64, 128, 256, 512},
  C = {64, 128, 256}, C ≤ R), the FC and attention shapes as tables, each DPE's port; then FC and attention, each with
  (1) the latency vs area Pareto front, subplot (a) of the results page (drawn in the page's own row of three panels,
  cropped to (a), so the axes size, labels and legend are the page's), old left, new right, and (2) the area and
  latency breakdown tables (FC: `fc_breakdown.py`'s, 128×64 and 512×256; attention blank). Both DSEs' scores equal
  their recorded `latency_area.json` exactly (the new in `results/adp/`, the old at git `5287081`); fronts: FC old
  512×128 → 256×128 → 256×64 → 128×64, new 512×256; attention old 128×64, new 128×64 → 256×64 → 512×64 → 256×128 →
  512×256. Self-test ALL PASS (25 checks). Published (private): https://claude.ai/artifact/Q44RjAhPfJCBfpFKCSmQ4y.
  Your question, why the old FC builds have a BRAM and the new ones none: the old one is the GEMM's adder tree.
  The old `gemm_top` (the FC run of 2026-10-10, reused without re-synthesis) held the tree as a 2-D array,
  `reg signed [31:0] tree [0:TREE_PIPE][0:NSLOT-1]`, which Yosys inferred as a memory and Parmys built from one RAM
  block (2026-10-15), on exactly the builds with $V > 1$; v3 re-coded it as one wide register vector on 2026-10-15
  (`df0c4e3`), and the bit-plane GEMM's tree is plain flip-flops per node (`s_q`, `c_q`), all in CLBs. Neither design
  holds data in a BRAM: x and y are on the build's pins, the weights preloaded. Not committed.
  - Same day (you: "add this throughput analysis to the attention section ... two tables each side"): attention gets
    "3. Throughput analysis", old left, new right. Each side: the crossbar's throughput W (values converted per cycle,
    passes back to back) with its values at I = 64, 128, 256 (old W = I / (⌈I/5⌉ + 8) = 3.0 / 3.8 / 4.3, capped by
    the 40-bit port at 5; new W = I / 10 = 6.4 / 12.8 / 25.6), then per doubling of I the throughput, cycles, area
    and Fmax of ViT-B/16 (the largest head) and JetFormer-150P (the smallest) from that DSE's builds at 128×64,
    256×128, 512×256 (QK^T, softmax and PV counts the same at every size). New ViT-B/16: W ×2.00 / ×2.00, cycles
    ×0.62 / ×0.77, area ×1.80 / ×1.98; old: W ×1.24 / ×1.13, cycles ×1.05 / ×1.77, area ×1.32 / ×1.58. The
    breakdown subsection stays blank. Self-test ALL PASS (40 checks); republished, version 2. Behind it, the
    fixed-count simulator study `work/tmp/i_scaling/` (both simulators at N_E 64, N_EP 128, N_EXP 2, N_OC 8 for
    every size: new cycles per block constant, old per block ∝ ⌈I/5⌉ + 8).
  - Same day (you: "just make 128x64 vs. 128x128, and 256x128 vs. 256x64. just 2 comparison table like what we have
    in the HTML", "the attention area breakdown is good. but the head should just the old on left and new on right",
    "the final results should be sqrt(ADP of FC, and ADP of attention) then rank not the normlaized score"; Decisions,
    2026-11-02). FC's breakdown is two comparison tables per side, 128×64 vs 128×128 and 256×128 vs 256×64, one
    variable at a time (128×64 / 512×256 gone; you declined a per-doubling-of-C table). On the fronts: old 128×64,
    256×64 and 256×128 are on it, 128×128 is off; new none of the four (512×256 alone). Old: C 64 → 128 doubles the
    drain $\lceil 8C/40 \rceil$ (13 → 26 cycles; its share about 25 → 40 % at R = 128, 17 → 29 % at R = 256); new: the
    latency split is the same within each pair ($19 + \lceil \log_2 V \rceil$ cycles for any C). Attention's
    subsection 2 gets the area split (DPE, CLB, BRAM) of ViT-B/16 and JetFormer-150P at 128×64, 256×128, 512×256, old
    left, new right (its latency split still open): old DPE 9–10 → 27–28 %, CLB 85–87 → 70 % (the CLB ×1.2–1.4 per
    doubling of I); new CLB 87–91 % at every size (×1.8–2.0 per doubling), DPE 6–7 → 11 %. A new section "Final
    results", old left, new right: per family the ADP, the geometric mean of $A \cdot D$ over its workloads (mm²·µs),
    and the configs ranked by $\sqrt{ADP^{FC}\, ADP^{ATT}}$ (`experiment.md` §5): old 128×64 (7.85) → 256×64 (8.21) →
    256×128 (9.69); new 512×128 (4.89) → 512×64 (5.32) → 256×64 (6.11) → 256×128 (6.25) → 512×256 (6.34), the order of
    $g$ (2026-10-28). `fc_breakdown.areaParts` takes an optional name (the attention rows have no K, N). Self-tests ALL
    PASS (`workload_page.py` 77 checks, `fc_breakdown.py` 68); four planted mutations caught (the ranking reversed, the
    256 pair swapped, DPE and CLB swapped, an arithmetic mean). You declined the first publish; on your "publish it"
    republished: version 3, public; its final section, read back, matches the local page. Not committed.
  - (your "then we should explain two metrics and give them good self-explained names", "should we explain what is a
    query tile? using a given workload example", "yes. please do so") **Attention's latency split: fill + query tiles
    × cycles per query tile + drain, in cycles.** `experiment.md` §4.4 first: the query tile ($S = \min(n, I)$
    queries, the RTL's run) and key block, the three phases, the throughput per crossbar $W$ (not in the docs until
    now), and its old names renamed ("front" → fill, "core" → the query tiles, the old formula's end "fill" → drain);
    §5's breakdowns row points to it. On the way: my "cycles per block" was the block interval (180 cycles in the new
    design), not one block's time (506 end to end); the old 128×64's first query tile waits for its keys (each QKᵀ
    job starts 34 cycles after its 16th K row: one block per 544 cycles, against the steady 209). New
    `dse/attn_phases.py`: per build the phases from the simulator's QKᵀ jobs at the priced row's mapping, the new design
    on this tree's simulator, the old on `958ce53`'s (git archive into `work/sim_958ce53/`); T equals the priced row's
    on all 54 + 72 builds; written to `results/attn_phases_{new,old}.json` (derived outputs, so in `results/`, per the
    layout decision), `--check` reproducing both byte for byte. The page: after the area tables, "Query tile" (the
    definition; ViT-B/16's 256 × 256 score matrix in 4 query tiles × 16 key blocks at 128×64; its tiles at each size;
    JetFormer-150P's 1 tile of 32; the formula), then the latency tables, old left, new right: new ViT-B/16
    689 + 4 × 2,883 + 335 = 12,554 → 1,321 + 2 × 2,902 + 643 = 7,768 → 2,600 + 1 × 2,890 + 509 = 5,999 (the tiles halve
    at the same cycles, the fill doubles); old 2,230 + 4 × 5,307 + 938 → 7,733 + 2 × 8,054 + 1,708 → 28,468 +
    1 × 13,674 + 3,110 (each tile slower, the fill ×3.5). Self-tests ALL PASS (`attn_phases.py` 28 checks,
    `workload_page.py` 96); eight planted mutations caught (cycles per tile rounded down, fill and drain swapped, key
    blocks for query tiles, the picture's query numbers off by one, the tables' sides swapped, the smallest head's line
    from the largest, the fill to the first job's end, no T_cycles check). Rendered at 1400 and 700 px (the long header
    wraps, so the old table's T fits). Not committed. My three strays, deleted by you: my first
    `results/new/attn_phases_new.json` and `results/old/attn_phases_old.json` (byte-identical to the files now in
    `results/`) and a preview, `results/workload/_attn_sub2_preview.html`. Then, simpler (your "simply explain the Query
    tile in a simpler way"; "each query is 16 keys" corrected: every query sees all n keys), and then without keys or
    the score-matrix picture (your "I guess we just need to mention how to calcualte the query tiles from given
    workload shape and I, and how will the query tiles scaled with I. I dont need to mention the keys"): the block is
    the rule, query tiles = n / min(n, I), "doubling I halves the query tiles, down to 1 once I ≥ n", worked for both
    heads at each size (256 / 64 = 4, 256 / 128 = 2, 256 / 256 = 1; 32 / 32 = 1), and the formula with its legend
    reworded. Self-test 96 checks; the eight mutations caught again (two now on the query-tile table). On your
    "publish it": republished, version 4 (public); its attention section, read back, matches the local page.
- 2026-11-03 **The close-out check of the DSE stage** (you: "whats the status? did we missing any updates or we need
  keep any updates trached in github? we are moving to next stage").
  - The check after your cleanup run: nothing reads the removed paths. The one code mention left is a record in
    `tools/copies.py`, the entry of the former copy `dse/results/fc_vtr_results.csv`, left as it is.
  - The gates and pages are as in Status 2026-11-03. `run_all.sh` ran on the tree; its non-image outputs hashed the same
    before and after (`work/tmp/gates_2026-11-03/results_{before,after}.sha`).
  - The pages, read back: ADP version 30 and the workload page version 4 are current; EDAP version 5 is behind in two
    text lines.
  - Found stale: this ledger's Status (it ended at 2026-10-27) and `memory.md` (no entry after 2026-10-28). Both are
    brought up to date; the commit plan is Needs you 30.
  - `cleanup_bitplane.sh`, reviewed before its first `--go` (your dry run): my list of 2026-10-23 held two files that
    F2 still runs, the v2 case generators of the crossbar and the GEMM (`simulator/tests/corpus.py` regenerates
    `work/corpus/{dpe,dpe_p29,gemm,gemm_p29}` with them). Removed from the list: 18 → 16 files. The 16 are proven
    unneeded in a copy of `v3/` without them, and the comments that called the generators retired are corrected
    (Needs you 30 (f)). You ran `--go`; the gates after it all exit 0 (`work/tmp/gates_2026-11-03/after_go/`).
  - On your "commit and push please": committed `38d7aa7` (the DSE work: 70 files, the 16 deletions and the four
    tables' renames into `results/new/` included) and `e971c1c` (your simulator-v2 work and the draft
    `docs/simulator_v2.md`, 9 files); then this record. Left out: `arch.info`, `rtl_flow/CLAUDE.md`. The push is
    yours: the agent's `git push` is denied (`! git push origin main`).
- 2026-10-24 14:45 **The watcher counts the sweep's rows again.** Its reports said "0 / 90 builds complete" since the
  fix: `dse_watch.py` kept only CSV rows whose hash equals the current circuit's, and the fix changed the 54 attention
  hashes while the running driver keeps its old ones. A row now also counts when its run folder exists on disk
  (`dse_watch.py` `report`); self-test ALL PASS; the watcher was restarted on the same driver (pid 4029079, the report
  numbering restarts at 0). Corrected status at 14:45, 17 h 18 min in: 41 / 90 builds complete, syntheses 56 / 90, VPR
  seeds 164 / 270, 8 ABCs (the four 512×256 and the four 256×256 heads, 16.5–17 h in), 4 VPRs, 24 FC syntheses
  waiting; no failure besides the two re-run ones. 2026-10-25 11:00: the watcher counted the attention table only ("46 / 90");
  it now reads both tables and names FC rows FC-KxN (self-test ALL PASS; restarted, pid 497978): 81 / 90 builds
  have their three seeds. 11:00 (you: "revise the progress report"): the report now splits the count per family and
  lists every remaining build with the state of its stages read from its run folder through `dse_resume.scan`
  (ABC or Parmys running and for how long, seeds counted / running (the resume tool's marked) / waiting at the gate /
  pending / killed / unroutable, a build complete in its folder whose table row is another folder's: merge pending);
  both self-tests ALL PASS; the watcher restarted once more, pid 501478. The 128×128 heads' syntheses took 13.4–14.4 h (BERT-base, BERT-Tiny,
  DeiT-T, ViT-B/16; 112 MB netlists), about 2.9× the watcher's raw ABC fit; at that ratio the 512×256 heads end
  2026-10-25 morning and the 256×256 heads 2026-10-25 night, each followed by three VPR seeds of 1–2 h [estimate].
