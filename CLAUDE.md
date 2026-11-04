# CLAUDE.md — NL-DPE crossbar-size DSE (branch `nifa++`)

## The project in one line
Which crossbar size $R \times C$ makes the best NL-DPE FPGA hard block for FC layers and for one head of textbook
attention, for a paper comparing NL-DPE with Azure-Lily. The DSE is done (90 VTR builds, 2026-10-23/26;
`dse/docs/experiment.md` §8–§9). The current stage (2026-11-03) is an NL-DPE target for the ATLAS compilation flow
(`atlas/`, the scope in `docs/atlas_support.md`); beside it, the simulator in `sim/` and the larger workloads it will
price.

## Layout
- `rtl/` the head's RTL: the `sim/` and `vtr/` twins, `tb/`, `oracle/`, `spec/`, `tools/` (`rtl/README.md`).
- `sim/` the simulator (`core.py`, `kernel.py`, `schedule.py`, `tests/`); `sim/legacy/` the RTL-exact one behind the
  published results (`sim/README.md`).
- `dse/` the experiment: `space.py`, `vtr/`, `results/` (frozen), `run_all.sh`, `price.py`, `smoke.sh`, `show.py`,
  `docs/` (`dse/README.md`).
- `atlas/` the ATLAS flow (`itsruthwik/atlas`) as a submodule, on its branch `nl-dpe`; `docs/` the documents that span
  the folders (`atlas_support.md`).
- `work/` runs and logs, gitignored. `LEDGER.md` status, decisions, open items. `memory.md` durable facts, settled
  decisions, pitfalls.

## Session start
1. Read `memory.md` (background; the repo wins on a conflict), then `LEDGER.md` (Status, Open items).
2. `git status`, `git log --oneline -5`.
3. `bash dse/smoke.sh` after touching the simulator or the DSE scripts (a minute). The RTL gates alone:
   `python3 rtl/tools/check_twins.py; python3 rtl/tools/lint_rtl.py; python3 rtl/tools/check_head_params.py`.

## Rules (the user's decisions; do not re-raise)
- **Runs.** `export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD/work/tmp`; every run file under `work/`, never on the root
  disk. A VTR run, or any long run, starts only on the user's explicit go, in the background, and is not polled; kill a
  process only by an explicit PID. A full iverilog launch needs the user's approval (RTL verification is small: 64×64
  crossbars). Paths handed to VTR are absolute.
- **The agent cannot** `rm`, `mv`, `git rm`, `git checkout --` or `git push`, and never force-pushes. To delete or
  move: write a script with a dry run and `--go` for the user to run. The user pushes (`! git push ...`). Commit only
  when asked.
- **RTL.** The twins are two hand-maintained files: no `ifdef` single source, no generated copy; shared edits go in
  both; `check_twins.py` gates the pair. Weights are preloaded at zero simulated time, never strobed. The synthesized
  netlist is the product: no runtime products (`a*b`, `idx % N`, `x[i*W +: W]`) in datapaths (`lint_rtl.py`); fix
  VTR problems by editing the RTL only, the flow is a black box read through pass/fail, Fmax, critical path and
  resources (no Parmys / Yosys / ABC / VPR internals). Gate every VTR result on the crossbar count. Per module:
  spec → oracle → model → RTL → GATE 2 on 64×64 → a VTR smoke of the module alone → composition.
- **Simulator.** The user develops `sim/`; the agent edits `core.py`, `kernel.py` and `schedule.py` only on the user's
  go. General and simple, no over-engineering; camelCase, the RTL's parameter names (`N_E`, `B_kv`); a check only where
  a contract needs one. Its target is 10–15 % of the RTL's cycles, not equality (decision of 2026-10-28), and
  generality over workloads and operators. `sim/legacy/` is frozen apart from path fixes.
- **ATLAS.** Edits inside `atlas/` go on its `nl-dpe` branch and are committed there first, then the gitlink here;
  keep `atlas/.gitmodules` as upstream has it. No target code before D1 and D2 are decided (`LEDGER.md` Open items
  6). `make setup` (the Keras-3 / TensorFlow venv) only on the user's go. Catapult, Questa and Vitis are not on this
  machine: the HLS and cosim steps run elsewhere; gemm-ip-gen's Icarus tests and VTR run here.
- **Docs first.** A parameter, workload or metric enters code only after it is in `dse/docs/` or `rtl/spec/`. One
  ledger. The attention row is a *head*, not a layer. Hardware numbers (cycles, Fmax, area) are estimates until a run
  backs them; say which run.
- **Results.** `dse/results/` is the frozen data of the sweep; `run_all.sh` rewrites it in place, so rehearse on a
  scratch copy (`DSE_RESULTS=/abs/path/to/copy`). Say "old" for the 40-bit design and "pre-bit-plane" for the RTL
  before 2026-10-22, never "v2".
- Settled decisions: `memory.md` (Settled decisions) and `LEDGER.md` (Decisions). Recurring traps: `memory.md`
  (Pitfalls).

## The experiment in numbers
- 9 configs: $R \in \{64, 128, 256, 512\}$, $C \in \{64, 128, 256\}$, $C \le R$, so $I = \min(R, C) = C$. The crossbar
  takes one bit plane of its $R$ rows per cycle and drains one plane of its $C$ columns; $P = 8$ planes; a pass alone
  takes 18 cycles and passes start every 10 (`rtl/spec/xbar.md`). 64×64 is also the RTL's validation size; the VTR
  smokes run at 128×64.
- FC: four GEMMs $(K, N) \in \{(512,128), (2048,256), (256,512), (512,512)\}$, batch 1, one pass of 19–24 cycles each.
  Attention: one head, six shapes (`dse/space.py`: $n \in \{32, 128, 256\}$, $d \in \{16, 32, 64\}$, $d_m$ up to 768),
  the fixed mapping $P_{proj} = 1$, $N_E = d$, $N_{EP} = 2d$, $N_{EXP} = 2$, $N_{OC}$ by the floor rule, $B_{kv} = 16$,
  $X_S = 16$, $B_q = S = \min(n, I)$.
- Cycles: the simulator's, weights preloaded, $T = t_{done} - t_{start}$. Energy: frozen per-operation prices
  (`sim/legacy/platform/nl_dpe.json`; `sim/nl_dpe.json` carries the same prices for `sim/`). Area:
  $(\mathrm{CLB} + \sum W H + 2\,\mathrm{mem}) \times 66{,}117$ MWTA from VPR's counts; the crossbar tile has
  $H = \lceil \max(R + 7, C + 5)/60 \rceil$ and $W$ from the cells, the ACAM, $R + 8C$ buffer bits and COFFE's local
  input crossbar, with no DAC (`sim/legacy/platform/area.py footprint`). Fmax: VTR, the mean of seeds 11/13/17 at
  channel width 300; FC-2048x256@512×64 routes on 6 of 20 seeds, its Fmax is the mean of 11/31/47 (the user's pick).
- Fronts (priced 2026-10-26, re-priced 2026-10-27 for the tile logic): FC 512×256 alone; attention 128×64 → 256×64 →
  512×64 → 256×128 → 512×256 (cycles fall with $C$, logic area and Fmax go the other way); across the families 512×64
  ($d$ 0.383) and 256×64 (0.390), then 512×128 and 128×64 tied (0.513 / 0.514). The pages:
  `dse/results/adp/dse_results.html`, `dse/results/edap/dse_results_edap.html`,
  `dse/results/workload/dse_workload_analysis.html`.

## History
This branch is `main`'s `v3/` laid out as the three folders (2026-11-03); the ATLAS stage joined it the same day. The earlier flows (`rtl_flow/`,
`softmax_study/`), the DSE-era scripts, the paper material and the ledger's full log stayed on `main`
(`main:v3/LEDGER.md`, `main:memory.md`); `git log --follow` crosses the renames. The pre-v3 history (the tag
`v2-final`, the branch `att-kernel`) exists only in the author's clone.
