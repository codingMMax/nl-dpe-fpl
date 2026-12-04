# results/ — the final numbers

| file | content |
|---|---|
| `results.csv` | the comparison at 128x64: one row per variant and block at BERT-Tiny, plus the softmax alone at three more shapes, every number with the run folder it came from |
| `attention_o_n2048.csv` | the 78 points of the sweep (exp.md section 3), one row each, from the VTR builds at $n = 2048$ (`work/vtr_run`). `seeds`: the seeds in the mean; `fmax_seed_mhz`: their Fmax; `fmax_mhz`: the mean (D17); `fmax_min_mhz`, `fmax_max_mhz`: the spread (R1); `accepted`: a seed that does not route and that the plan accepts (D24, D27); `extra`: an extra seed, not in the mean, except a seed that `status.IN_MEAN` names (D27: seed 19 of DPE-based 576 at $512 \times 128$ is in `seeds` and in the mean); `done`: the seeds of the plan that are valid or accepted |
| `attention_sweep.csv` | the 390 rows of the sweep: head, crossbar, $d_{model}$, $n$, the DIMM share of the FLOPs `dimm_share` (percent); tiles and Fmax from the build at $n = 2048$, cycles at each $n$, µs, ADP, the throughput per area `inf_s_tile` ($10^{6} / \mathrm{ADP}$), the compute density `mflop_s_tile` (the FLOPs of one inference times `inf_s_tile`, in MFLOP/s per tile; D30, no chart since D31), the `gain` over the DSP-only head (its ADP over the ADP of the head: higher is better; exp.md section 4, D28), its seed range (`gain_lo`, `gain_hi`) and its two parts (`area_gain` = DSP-only tiles / tiles, `time_gain` = DSP-only µs / µs) |
| `time_split.csv` | the 390 rows of the sweep in three parts (D32): `fill` (the start to the first $QK^\top$ job), `core` ($QK^\top$, softmax, $PV$), `drain` (the output projection after the core), in cycles; `cycles` = fill + core + drain = the cycles of `attention_sweep.csv`; `scores_per_cycle` = $n^2$ / core. Chart 5 takes the core cycles at $n = 2048$ |
| `dpe_vs_dsp.html` | the source of the published page (artifact `B7NRWjkF4TYCG8gq9gKWvw`); the publish step adds the HTML frame |

Columns of `results.csv`: `variant` (dpe, hybrid, dsp), `block`, `size` (the head name, or the standalone size),
`dpe_size` (the crossbar), `shape`, `xbar` / `dsp` / `clb` / `mem` / `io` (VPR's placed block counts), `device` (VPR's
auto size), `tiles` ($\mathrm{CLB} + 6\,\mathrm{xbar} + 4\,\mathrm{dsp} + 2\,\mathrm{mem}$), `fmax_mhz` (VPR, seed 11,
channel width 300), `cycles`, `us` (cycles / fmax), `cycles_source` (which simulator and what the count spans),
`run_dir` (the folder holding `result.json`, `elab.log`, `flow_s11.log` and `s11/`, relative to the repository unless
absolute), `note`. An empty VTR column means the circuit has no build yet; the note says why.

Provenance: the file is generated, never typed, from the `result.json` records under `dsp_study/work/runs/` by

```
python3 dsp_study/scripts/run.py table --csv dsp_study/results/results.csv
```

A record's cycles come from a simulation run in this folder. Its VTR part is either a build made in this folder (the
DSP DIMMs, the DSP projection, the DSP softmax at its three other shapes, both new heads: an empty `note`) or a build
made before the move and imported by `scripts/import_runs.py`, which copies a record only when its placed crossbars
and DSPs equal the mapping's expected counts and writes where it came from into `note` (the DPE rows, the softmax at
BERT-Tiny, the hybrid softmax, the EXP/LOG unit; the DPE head and the DPE PV DIMM are stage-1 builds). Last
generated 2026-11-10, 25 rows.

## The head with output projection: the sweep at n = 2048 (2026-11-20)

The files are generated in this order, from `dsp_study/`:

```
python3 scripts/collect.py --csv results/attention_o_n2048.csv
python3 scripts/head_sweep.py --csv results/attention_sweep.csv
python3 scripts/time_split.py      # about 2 minutes with 12 processes
python3 scripts/page.py
python3 tb/test_head_sweep.py
python3 tb/test_page.py
```

- `collect.py` reads the seed records of the 78 builds (`work/vtr_run/<impl>/<d_model>/<RxC>/<seed>/vtr.json`;
  `status.py` finds the state and the text of each seed). A seed is in the mean when its record is valid and of the
  current text and sizing rule. The counts, the tiles and the device of the seeds of a point must be equal, the tiles
  must follow the formula of exp.md section 4, and the crossbar and DSP counts must be those of the mapping; if not,
  the script stops.
- `head_sweep.py` takes the cycles of the Hybrid and DSP-only heads from `scripts/dsp_cycles.py` and of the
  DPE-based head from the records of the legacy simulator (`work/runs/dpe/<RxC>/attention_o_<shape>/result.json`,
  exp.md step 3). A row with no ADP has the status that says why: running, unavailable, no cycles.
- `page.py` changes only the two blocks between the `gen:` markers of `dpe_vs_dsp.html`, and the style block
  between `/* trend:css */` and `/* /trend:css */`. The DSP-only head is the baseline; the DPE-based and the Hybrid
  heads get the same charts (D28). (1) The win map: one row for each crossbar, a map for each head, a cell for each
  $d_{model}$ and $n$ with the gain, in the colour of the head that is better. (2) One row for each crossbar: (a) the
  gain against $d_{model}$, a band over $n$ with the lines of $n$ = 128 and 2048, a ring where the DPE-based head
  becomes better; (b) the break-even map (`head_sweep.break_even`), the region of $d_{model}$ and $n$ where the
  DPE-based head is better, with the seed range and the six models. (3) One row for each
  crossbar, a panel for each $d_{model}$: the FLOPs share behind and the throughput per area of the three heads in
  front (right axis, log; higher is better; D31). (4) One row for each crossbar, a panel for $n$ = 128 and 2048,
  $d_{model}$ on the x axis: the normalized ADP (DSP-based = 1, lower is better, log axis) of the projections
  (ADP of Hybrid-based $R \times 64$ ÷ ADP of DSP-based), the attention core (ADP of DPE-based $R \times C$ ÷ ADP of
  Hybrid-based $R \times 64$) and the DPE-based head (their product), the region where the head is below 1 shaded
  (`head_sweep.effects`, exp.md section 4, D36, D37). (5) The throughput density of the attention core at
  $n = 2048$, in GOPS per 1k tiles, of each head against the crossbar (`head_sweep.core`; the core area is an
  estimate; D33). Charts 4 and 5 name the heads DPE-based, Hybrid-based and DSP-based (D37).
  `--builds`, `--split` and `--out` write a draft from other files to another page file.
- `time_split.py` takes the parts of the Hybrid and DSP-only heads from `dsp_cycles.py` and runs the legacy
  simulator for the first $QK^\top$ job of each DPE-based point. It stops if a row does not add up to the cycles of
  the sweep, or if the end of the head differs from `head_cycles` of the record.
- A value that a point does not have takes out only its own cell, mark or bar; the chart names it.
- `scripts/render_page.py --page <file>` (with `atlas/.venv/bin/python`) writes PNG files of a page source, light and
  dark, to `work/tmp/page_render/`. Look at them before a publish.
