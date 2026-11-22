# Design note: the output projection

Date: 2026-11-13. Status: the user made the four decisions. The three heads have the output projection and pass
their small tests. No VTR build exists for it.

This file has only the work that is not built. The modules that are built and tested have no note here: the comment
at the top of each RTL file gives its function and its main numbers, and `README.md` gives the list of the modules.

## Goal

- Add the output projection to each of the three heads.
- Do not change the three heads of today. Their simulations stay valid.
- Use small tests only.

**The output projection.** It is one more GEMM after the head.

| | Size |
|---|---|
| Input | The output of the head: $n$ rows of $d_{head}$ values |
| Weights | $d_{head} \times d_{model}$ (the share of one head) |
| Output | $n$ rows of $d_{model}$ values |

**The design.** The output projection is the projection module of each head, `proj.v`, with different sizes. Each
head gets a new top module. It contains the head of today, one new buffer, and that projection module.

| Head | New buffer | Projection module | It adds at $d_{model}$ 128 / 192 / 768 ($128 \times 64$) |
|---|---|---|---|
| DSP-only | Row buffer | `dsp_proj` of `dsp/proj.v` | 256 / 384 / 1,536 DSPs |
| Hybrid | Row buffer (the same module) | `dpe_proj` of `hybrid/proj.v` | 2 / 3 / 12 crossbars |
| DPE-based | Bit-plane buffer | `gemm_top` of `dpe/proj.v` | 2 / 3 / 12 crossbars |

- **Why a buffer.** The head computes the query rows in groups (softmax runs). It gives the output rows of one
  softmax run in a burst. The projection takes the rows more slowly.
- **New RTL.** Two buffers and three top modules, all in `attention.v` of each folder. The frozen `rtl/` does not
  change. The modules are `o_rows`, `dsp_attention_o`, `hybrid_attention_o`, `o_planes`, `dpe_oproj` and
  `dpe_attention_o`.
- **At $512 \times 128$.** The DSP-only head adds 512 / 768 / 3,072 DSPs. The other two heads add 1 / 2 / 6 crossbars.
- **These numbers are estimates.** A VTR build replaces them.

**Time.** The projection of one softmax run operates while the head does the next softmax run. Thus only the last
softmax run adds time, and the added time does not increase with $n$. The cycle models give these values at
$d_{model} = 768$:

| Head | Added cycles at $128 \times 64$ | At $512 \times 128$ |
|---|---|---|
| DSP-only | 1,689 (2,023 at $n = 128$: the second pass waits) | 2,193 |
| Hybrid | 541 | 1,181 |
| DPE-based | 587 | 1,200 |

The $512 \times 128$ values of the Hybrid and DSP-only heads have no simulation.

**Tests (done 2026-11-13; each has 0 wrong words).**

| Test | Checker | Run time |
|---|---|---|
| The Hybrid and DSP-only heads with the projection, at $(32, 64, 32)$, $(32, 96, 32)$ and $(128, 96, 32)$ | `tb/check_attention_o.py` | 3 to 65 seconds for each case |
| The DPE-based projection alone (`dpe_oproj`): 6 cases, one at $512 \times 128$ | `tb/check_dpe_oproj.py` | 17 seconds for all |
| The DPE-based top module: an elaboration at two shapes, with no simulation | iverilog | Seconds |

- The DPE-based head has no RTL simulation, as before. Its cycles come from the legacy simulator, plus the schedule of
  the buffer. The 6 cases of `dpe_oproj` check this schedule against the RTL.
- The cycle models are equal to all these simulations (`tb/test_dsp_cycles.py`).
- Not done: one VTR build of each head at $(128, 128, 64)$. It needs the user's approval. The expected counts are
  220 crossbars (DPE-based); 9 crossbars and 289 DSPs (Hybrid); 1,313 DSPs (DSP-only).

**Decisions (the user, 2026-11-13).** The rule is: the output projection is `proj.v` of the head, with different
sizes.

| # | Question | Decision |
|---|---|---|
| 1 | How large is the output projection of one head? | $[n, d_{head}, d_{model}]$: the share of one head |
| 2 | How many DSPs does the DSP-only head use for it? | The same number as one Q, K or V projection |
| 3 | When does the DSP-only head compute it? | After each softmax run |
| 4 | Which format does the Hybrid head give at its output? | Values, because `dpe_proj` does not change |

**One limit of `dsp_gemm`.** It accepts only a power-of-two number of columns. 192 and 768 are not powers of two.
Thus the DSP-only head uses three `dsp_proj` modules at these two sizes. The total number of DSPs is the same.

## Older notes

The notes of the modules built before 2026-11-13 (steps 1 to 7) are not in this file. Some RTL comments name
`design_notes.md step N`. That text and the long RTL comments of before 2026-11-13 were in `work/archive/`, which the
user deleted on 2026-11-21.
