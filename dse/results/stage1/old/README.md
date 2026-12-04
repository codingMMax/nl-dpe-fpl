# dse/results/stage1/old — the old design's DSE results (frozen)

The old design is the 40-bit crossbar port: 5 bytes per cycle each way, so a pass loads its rows in
$\lceil 8\,\mathrm{rows}/40 \rceil$ cycles, fires in 10 and drains its columns in $\lceil 8\,\mathrm{cols}/40 \rceil$.
It is the pre-bit-plane RTL at $N_E = 2d$ on the old, logic-only crossbar tiles, over 12 configs ($R$ up to 1024,
128×256 included). The files are verbatim copies of its last committed state, and nothing in the pipeline writes them
(`dse/stage1/data.py` `OLD_SOURCES`; the results layout of 2026-11-02, LEDGER). The live results are in `../new/`.

| file | rows | git source | what |
|---|---|---|---|
| `attn_vtr_results_old.csv` | 72 | `5287081:v3/dse/results/attn_vtr_results.csv` | VTR of the 72 attention builds (the run of 2026-10-15/16, seeds 11, 13, 17) |
| `attn_priced_results_old.csv` | 72 | `5287081:v3/dse/results/attn_priced_results.csv` | the old simulator's cycles and energy, with the VTR counts priced on the old tiles |
| `fc_vtr_results_old.csv` | 48 | `5287081:v3/dse/results/fc_vtr_results.csv` | VTR of the 48 FC builds (the FC run of 2026-10-10; the same rows are in `sim/legacy/tests/ref/vtr_results.csv`) |
| `fc_priced_results_old.csv` | 48 | `5287081:v3/dse/results/fc_priced_results.csv` | the same for FC |
| `critical_path_old.json` | 120 builds | `958ce53:v3/dse/results/critical_path.json` | the old simulator's critical path of every build, by kind and by module (the tables at `958ce53` equal those at `5287081`) |

`python3 dse/stage1/data.py --check-old` compares every file with its git source byte for byte; `--extract-old` writes a
missing one again. `python3 dse/stage1/fc_breakdown.py --old` reads the FC files (`--new` the new design's).

- The builds' run folders are gone, so nothing beyond these tables is left of the runs (the `dir` and `run_dir` columns
  name folders that no longer exist).
- On every FC build with $V > 1$ the one memory block is the GEMM's adder tree (Yosys inferred its register array as a
  memory and Parmys built it from a RAM block; LEDGER 2026-10-15), so the FC CLB counts leave the tree out.
- Commits from `8acf73c` (2026-10-23) on re-price these VTR counts on the row-parallel tiles with the old cycles, a mix
  of the two designs; that state is not kept here.
- The old stage analysis is `../stages/` (frozen; `dse/stage1/docs/attention_stages.md`).
