# simulator-v2 — a light cost model for the v3 DSE (design)

Status: **superseded premise, 2026-10-28.** This draft requires $T$ to equal v3's, and writes the RTL's timing rules
as equations. Your goal is the opposite (LEDGER Decisions 2026-10-28): generality across workloads and operators, and
ease of use, with 10–15 % on cycles. The doc will be rewritten once the form is chosen. §2.3 (the ledger and its
prices), §3.3 (the `core.py` fixes) and the validation data of §6 still apply.

Original status: 2026-10-27, a draft for your review. Nothing is implemented beyond your `simulator-v2/core.py`
(`Core`, `CorePass`) and `testCore.py`. This doc changes no code, RTL or result. The decisions D1–D6 (§9) are yours.

## 1 Overview

**What it is.** A Python cost model that turns one DSE row into the numbers `dse/run_all.sh` prices. A row is an FC
GEMM or one attention head on an $R \times C$ NL-DPE config. The numbers are:
- the cycles $T$;
- the crossbar count;
- the energy ledger;
- the end of the projection stream;
- a stage view of $T$: the critical path, and the busy time per stage.

Area and Fmax stay VPR's (`docs/experiment.md` §5).

**Why a new one.** `v3/simulator/` is a timed-dataflow twin of the RTL: modules with RTL ports, credit routes, an
event engine, bit-exact values and a traced time type. It is 3,868 lines without tests (core 1,356, models 2,041,
platform 471), plus 3,605 lines of tests. Most of it serves RTL verification, not the DSE:
- GATE 1 values: the `*Math` classes, ~360 lines plus 40 `if self.math` guards;
- GATE 2 event lines: `PortSpec` framing, `PortEvent`, `eventLines`;
- port contracts: the engine's protocol checks and `ContractError`;
- RTL structure: `Params` / `Derived` / `checkDomain` in 5 modules.

The DSE runs it with the values off (`platform/rows.py`) and reads about a dozen aggregates. The trace that the
critical path needs is on by default and costs ~3× the run time (`docs/simulator.md` §3.1).

**Hard requirements.**

| requirement | target | why |
|---|---|---|
| rows | 36 FC + 54 attention on the 9 configs (`dse/space.py`) | the experiment |
| $T$ | equal to v3's on every DSE build (D1) | the fronts hinge on gaps of 0.2–2 %: attention $G_{ADP}$ 128×64 0.332 vs 256×64 0.339; cross-family $d$ 512×128 0.513 vs 128×64 0.514. The repo's only head closed form (`dse/stage_analysis.py`, pre-bit-plane) was 12 % (JetFormer) and 17 % (ViT) low (LEDGER 2026-10-19) |
| energy | every `e_*` column equal to v3's after the CSV's rounding | the same prices (`simulator/platform/prices.py`) |
| crossbars, passes | equal | |
| size | ≤ ~900 lines without tests, `core.py` included [target] | the point of the rework |
| speed | the 90 rows in ≤ ~2 s [estimate; v3: ~0.03 s per head without the trace, ~3× with it] | |
| absent | an event engine, port objects, credit routing, values above one crossbar | |

**Design principle: equations, not a netlist.**
- v3 derives time by delivering windows through a wired graph. v2 writes the timing rules that the specs already state
  (`ip/*/spec.md` §5, `ip/softmax/acc_spec.md` §5, `top/spec.md` §5) as memoized functions of a unit index:
  `xReady(p, k)`, `qkDecide(j)`, `tileOpen(j)`, `logDecide(j, w)`. Each one is `max(...) + offset`.
- **Why this is sound:** every wait in the head points to a strictly earlier unit (`architecture.md` §5.3). So the
  schedule is a max-plus recurrence without cycles, and it can be evaluated directly, in any order, with no event
  queue.
- **What it beats:**
  - the event engine, on size: there is no framework;
  - a closed form, on accuracy: the credit loops and the run boundaries, which make $T$ non-additive, stay exact.
- **What does not change:** the rules stay the RTL's timing, because the RTL is where $T$ comes from. What goes is
  the netlist mirroring: modules, ports, routes, `need()`, `STEP_METHODS`. Each rule is one line that cites one spec
  row.

**What v2 is not (D2).**
- It computes no values above one crossbar.
- It writes no event lines.
- It checks neither port contracts nor RTL structure.

Those stay with `v3/simulator/`, which is frozen as the RTL-pinned reference for the case writers (GATE 1 and 2),
`dse/vtr_dse.py`'s elaboration check and `tools/check_head_params.py`. The trust chain becomes
RTL → v3 (GATE 2) → v2 (G2, §7).

## 2 Interfaces & data formats

### 2.1 Platform (`simulator-v2/nl_dpe.json`, read by `Core`)

Used as they are: `compute_tile` (`rows`, `cols`, `input_bit_slices` = $P$, the crossbar, buffer and ACAM prices and
areas, `acam.modes`); `fabric.clb.add_pj`, `compare_pj`; `fabric.block_ram` (40-bit port, 0.0495 pJ per access);
`footprint`.

**To add:** the port price per bit, $0.0495/40 = 0.0012375$ pJ (`ip/xbar/spec.md` §6; v3's `nl_dpe.json` `port`).

### 2.2 Inputs

- FC: `fc(core, M, K, N)`, extent "used" (P29).
- Head: `Head(core, n, d_model, d, **mapping)`. The mapping defaults to the DSE's fixed mapping (§5), and a keyword
  overrides one value (for example `N_E` from the VTR line, as `dse/attn_rows.py` does today).

### 2.3 The result

`Result` (a dataclass), one per row:

| field | type | meaning |
|---|---|---|
| `T` | int | cycles: FC, the last output word + 1; head, `done` − $t_s$ as `platform/rows.py` takes it (`done` = the last $O_8$ plane + 2) |
| `crossbars` | int | the sum over the stages |
| `ledger` | dict stage → `Ledger` | stage ∈ {gemm, qk, sm, pv, acc}; FC has gemm only |
| `projectionEnd` | int or None | the last projection output word − $t_s$ (head) |
| `path` | dict (stage, kind) → int | the critical path; kind ∈ {dpe_load, dpe_compute, dpe_drain, stream, logic} (v3's trace kinds) |
| `busy` | dict stage → int | the union of the stage's service intervals |

`Ledger` is a `Counter` with these keys:

| key | unit | price |
|---|---|---|
| `("pass", mode, rowsUsed)` | passes | pass: $P e_{cell} R C + e_{acam} C + 3\,rowsUsed\,e_{in} + 2 C e_{out}$; port traffic: $(rowsUsed + C) P e_{port}$ |
| `"add"` | CLB adds | 0.08498 pJ |
| `"compare"` | CLB compares | 0.26439 pJ |
| `"memRead"`, `"memWrite"` | bytes | $\lceil 8b/40 \rceil \times 0.0495$ pJ, the ceiling taken on the summed bytes |

Setup (reported apart): $crossbars \cdot \lceil 8RC/40 \rceil \cdot 0.0495$ pJ.

**Invariants** (each one a test):
1. The path sums to $T$ exactly, and no segment is negative.
2. The stage ledgers sum to the total, key by key. `passes` is the sum of the pass counts.
3. Same parameters, same `Result`: nothing reads data.
4. A rule's time is ≥ each of its arguments, and for one rule unit $j$'s time is ≥ unit $j-1$'s (in-order units).
5. Equality with v3 (G2).

## 3 Architecture

### 3.1 Files (all in `v3/simulator-v2/`)

| file | holds | ~lines | now |
|---|---|---|---|
| `core.py` | `Core` (geometry, modes, tile shape, block area, `run` = one crossbar's values); `CorePass` (one pass's event offsets and energy) | 230 | yours; the fixes of §3.3 |
| `timing.py` | `Time`, `latest`, `after`, `path`, `busy` (§4.1) | 50 | new |
| `ledger.py` | `Ledger`, `price(ledger, core)` → the `e_*` terms | 60 | new |
| `gemm.py` | `Gemm`: $V$, $H$, `L_W`, the extent, `burst(m)`, `outWord(m, b)`, `counts()` | 60 | your stub (does not parse) |
| `dimm.py` | `Dimm`: converters, stagers, slots, jobs, waves; `counts()` | 120 | empty |
| `softmax.py` | `Softmax`, `Accumulator`: tiles, blocks, runs, job groups; `counts()` | 160 | new |
| `head.py` | `Head`: the mapping, the X stream, `att_ctrl`'s offers, the wiring → `Result` | 150 | new |
| `fc.py` | `fc()` → `Result` | 30 | new |
| `rows.py` | `Result` + a VTR row → one priced CSV row with v3's columns | 100 | new |
| `tests/` | `testCore` (yours), `testTiming`, `testGemm`, `testDimm`, `testSoftmax`, `testHead`, `checkAgainstV3` | | |

**Imports:** `core` ← `timing`, `ledger` ← `gemm`, `dimm`, `softmax` ← `head`, `fc` ← `rows`. Only
`tests/checkAgainstV3.py` imports `v3/simulator/`.

### 3.2 A kernel

A kernel is a plain class built from `(core, its parameters)`:
- derived values are attributes set in `__init__`, named as the spec names them (`T_W`, `NWB`, `L_W`);
- `crossbars`: an int;
- the rules: methods memoized on their index (`functools.cache`), each returning a `Time`;
- `counts()`: a `Ledger` in closed form of the parameters (spec §7), not counters bumped inside the rules;
- the spec's named latencies (`DEC_LAT`, `START_LAT`, `OUT_LAT`, ...) are constants in one block at the top of the
  file, with the spec's names.

There is no `Params` / `Derived` pair, no ports, no `need()`, no `checkRules` table. A domain guard is a plain `raise`,
and only where the RTL has an elaboration guard.

**Wiring.** A kernel gets its inputs as callables: `Dimm(core, ..., aArrive=..., bArrive=...)`. `Head` builds the
kernels and then hands each its upstream and credit callables. Two-way edges (the X stream ↔ the QK staging credits)
need no special care: the rules are evaluated lazily, so the order of construction does not matter.

**Why memoized rules, not one explicit loop?** The head interleaves several index spaces: tokens $i$, jobs and tiles
$j = rB + b$, DIMM waves, accumulator waves, runs. Job $j$ needs the tokens up to $(r+1)S$, and token $i$'s
`x_rdy` needs staging credits from earlier jobs. A memoized function per rule resolves the interleaving by itself.
`Head.run()` warms the rules in index order (tokens, then $j = 0, 1, \ldots$), so every call finds its earlier units
cached and Python's recursion stays shallow. The cost is $O(n + R_b B (T_W + W))$ rule evaluations.

**Why keep `Core` / `CorePass`?** They are the platform seam: geometry, area, a pass's timing and energy, and the
output stage's modes all live in one place. The rules take the pass offsets from `CorePass`, so a platform with a
different pass (Azure-Lily's ADC, phase E) changes the offsets, not the rules.

### 3.3 Changes to `core.py` (yours; on your go)

1. **The pass timing** (bit-plane, `ip/xbar/spec.md` §4). A lone pass takes $2P + 2$ = 18 cycles, and passes start
   every $P + 2$ = 10.
   - Today `pass_cycles['per_pass']` = load + drain = 16. `interval` = max(8, 10, 9) = 10 is right.
   - Proposed: `latency` = $2P + 2$ and `interval` = $P + 2$, plus the offsets from `load_start`: `acam` $+P+1$,
     `drain_start` $+P+2$, `drain_end` $+2P+1$.
2. **The port traffic.** `pass_energy_pj` lacks the $(rowsUsed + C) P e_{port}$ term. On FC row 1 (64×64,
   512×128), v3 charges 20.2752 pJ for its 16 passes. It goes in `CorePass` as `traffic_pj`, apart from the pass
   energy (the CSV keeps `e_traffic_pj` apart).
3. **`run` returns values only.** `Core.run`'s cycle counter `t` and `CorePass.run`'s cycles leave it, and the timing
   stays in `CorePass`.
4. **`testProgram`:** `program()` stores int32 weights where the test expects int64 (the open failure, 6 of 7 pass).
5. The `drain_bandwdith` typo.

## 4 Algorithms

### 4.1 Time with a cause (`timing.py`)

```python
@dataclass(frozen=True)
class Time:
    t: int
    by: "Time | None" = None     # the argument that set it (the argmax of the rule's max)
    stage: str = ""              # gemm, qk, sm, pv, acc, ctrl
    kind: str = ""               # dpe_load, dpe_compute, dpe_drain, stream, logic

def latest(*ts): ...             # the max by .t over the non-None arguments; on a tie, the first (v3's readyAt)
def after(x, d, stage, kind):    # Time(x.t + d, x, stage, kind)
def path(done, start): ...       # walk .by from done to start, charging t - by.t to (stage, kind)
```

- **The path** sums to `done` − `start` by telescoping. It replaces v3's `Time(int)` with its global `label()`
  stack (28 sites) and the engine's `traced` switch.
- **Busy time:** each service rule (a pass, a tile read, a job) appends `(stage, start, end)` to a list on the
  `Head`, and `busy` is the union length per stage. This is the view that the 2026-10-27 Status asked for ("the busy
  view ... proposed, not started").

### 4.2 FC

- **The code** is `Gemm` alone with the head's rules: burst $m$ = `latest(start, acam(m-1) + 1)`; output word $b$ =
  `drain_start` + `L_W` + $b$. So FC gets its path the same way the head does.
- **The closed form is the test** (your rule of 2026-10-14, "closed forms are tests only"):
  $T = 10M + 8 + L_W$ with $L_W = \lceil \log_2 V \rceil + 1$ ($V = 1$: $L_W = 1$).
  - Checked today on all 36 rows of `fc_priced_results.csv`: 36 equal.
- **Counts per row:**
  - $VH$ REGULAR passes, with `rowsUsed` = $K$ if $V = 1$, else $R$;
  - $N(V - 1)$ adds;
  - $N$ bytes written.
  - Checked by hand on rows 1–2 (64×64): 896 adds; 26 and 52 BRAM accesses.

### 4.3 The head: the rule inventory

**Units.**
- Tokens $i < n$: copy $p = i \bmod P_{proj}$, $k = \lfloor i/P_{proj} \rfloor$.
- Jobs and tiles $j = rB + b < R_b B$.
- DIMM waves $t < T_W$.
- Accumulator waves $w < W$.
- Runs $r < R_b$.

Every rule below is `latest(...)` of the listed terms plus an offset taken from the cited section.

| rule | index | the latest of | spec |
|---|---|---|---|
| `xReady(p, k)` | token | the copy's GEMMs ready after burst $k-1$; $t_{qa}(\lfloor t/NB_A \rfloor - 2) + 1$; $t_{qb}(\lfloor t/B_{kv} \rfloor - 2) + 1$; $t_{pb}(t - 4P_{proj}) + 1$; $t_s + 1$ | `top/spec.md` §5 |
| `gemmOut(i, b)` | token, plane | the burst's `drain_start` + `L_W` + $b$ | `ip/gemm/spec.md` §5 |
| `convDrain(row)` | row | port cycle + `CONV_IN_LAT`, then the pass rule on the converter | `ip/dimm/spec.md` §5 |
| `transWrite(q)` | A/B group | $t_c(q) + 1$; $t_e(q-1) + K_s$. Credit at $t_e + K_s$ | dimm §5 |
| `stagerWrite(w)`, `rowWrite(t)` | window / row | $t_c(w) + 1$, $t_e(w-1) + E_{wp}$; $a_{last}(t) + 1$, $t_w(t-1) + 1$ | dimm §5 |
| `qkJob(j)`, `pvJob(j)` | job | $t_s + 1$; the previous job's $t_{go}$ | `top/spec.md` §5 |
| `jobDecide(j)` | job | $t_{in} + 1$; A and B valid; slices idle; $t_{cr}(j - C_{CAP}) + 1$. Then $t_{go}$ = +`DEC_LAT` | dimm §5 |
| `wave(j, t)` | wave | the pass rule on the farm, from $t_{go}$ + `START_LAT` | dimm §5, `ip/xbar/spec.md` §4 |
| `jobDone(j)`, `idle(j)` | job | the last output word + `DONE_LAT`; the last `drain_end` + `IDLE_LAT` | dimm §5 |
| `tileOpen(j)` | tile | reader idle; armed; $ret(b-2)$ + `RET_LAT`; the `lp` and `la` credits; first plane + `FIFO_LAT` | `ip/softmax/spec.md` §5 |
| `tileRead(j, i)` | word | $r_{i-1} + 1$; $t_{arr}(w, c)$ + `FIFO_LAT` | softmax §5 |
| `expPass(g)`, `spDone(j)`, `wait(j)`, `carry(j)`, `ret(j)` | block | the core recurrence | softmax §5 |
| `smRun(r)`, `logL(r)`, `smDone(r)` | run | `busy` low; $t_{cd}$; the `ll` credit | softmax §5, `top/spec.md` §5 |
| `logDecide(j, w)`, `expDecide(j, w)` | job | ready; leader ready − `PRE`; previous + `GAP` | `ip/softmax/acc_spec.md` §5 |
| `o8(r)`, `done` | run | the last epilogue's `drain_start` + `E9_LAT` + $P - 1$; `run_done` + `DONE_LAT` | acc §5, top §5 |

The specs' "until 2026-10-22" lines are history and are not implemented.

### 4.4 Counts

Each kernel's `counts()` writes its spec's §7 as products of the parameters:
- GEMM (`ip/gemm/spec.md` §6);
- DIMM (`ip/dimm/spec.md` §7);
- softmax (`ip/softmax/spec.md` §7);
- accumulator (`acc_spec.md` §7).

For example, the softmax per block has $NWB$ EXP passes ($I \times I$), one carry-LOG ($S \times S$), and one carry-EXP
for $b \ge 1$; it does $SB_{kv} + S$ compares and $2SB_{kv} + 2S$ adds. G2 pins every count to v3's per-role
`Counts` on every build; the counts are not re-derived from the rules.

### 4.5 Values

Only `Core.run` computes values: one pass's bytes (the bit-plane accumulation, the four forms, `trunc8`), tested
against the oracle's crossbar form. No kernel computes values (D4).

## 5 Policies

- **The mapping.** The `Head` defaults are the DSE's fixed mapping (`docs/experiment.md` §2, `top/spec.md` §9):
  - derived: $I = \min(R, C)$, $S = \min(n, I)$, $R_b = n/S$, $B = n/B_{kv}$, $V = \lceil d_m/R \rceil$;
  - fixed: $P_{proj} = 1$, $N_E = d$, $N_{EP} = 2d$, $N_{EXP} = 2$, $B_{kv} = 16$, $X_S = 16$, $B_q = S$;
  - $N_{OC}$ by the floor rule in its pre-bit-plane form (`architecture.md` §5.2: held there since 2026-10-22).
  - Crossbars: $N_{xbar} = 3P_{proj}V + 3P_{proj} + N_E + N_{EP} + N_{EXP} + 2 + 2N_{OC}$ (`top/spec.md` §7).
- **Domain:** v2 enforces only the RTL's elaboration guards. A mapping outside them raises `ValueError` with the
  guard's text.
- **Ties** go to the first argument of `latest`, as in v3's `readyAt`. The critical path depends on this; $T$ does
  not.
- **Extent:** FC is "used" (P29). The extent changes the energy, never the time (`ip/xbar/spec.md` §4).
- **Drain:** every pass drains $P$ planes of all $C$ columns (2026-10-18, and the bit-plane rule).
- **The `e_mem` ceiling:** taken on the summed bytes for `e_total`. For the role columns it is taken per v3 instance:
  the $3P_{proj}$ GEMM copies are priced apart. So the CSVs stay byte-identical.

## 6 Validation plan

| gate | what | pass |
|---|---|---|
| G0 | `core.py`: `testCore` (7 tests); the pass rule $T(M) = 10M + 8$ and the event offsets | all |
| G1 | per kernel, the spec's closed form with every input early: GEMM $10M + 8 + L_W$; DIMM, softmax, accumulator as each spec's §8 states it | equal |
| G2 | `checkAgainstV3.py`: v2 against v3 (without values) on the 90 DSE builds and on ≥ 200 seeded random in-domain heads. Compared: $T$, crossbars, the pass histogram per stage, adds, compares, memory bytes, `projectionEnd`, the path at 4 stages (GEMM, $QK^T$, softmax, PV, as `dse/config_table.py` maps the roles) | all equal (D1) |
| G3 | `run_all.sh` on v2's rows. Must be byte-identical to today's: the priced CSVs (less D3's columns), `breakdown.json`, `latency_area.json`, `critical_path.json`. FC's `e_*` are written unrounded, so `price()` sums the ledger in v3's key order (`prices.energy`); a last-bit float difference that remains is reported, not hidden | identical |
| invariants | §2.3 on every G2 head | all |

**The adversarial heads in G2:**
- $R_b = 1$ ($n \le I$); $B = 1$ ($n = B_{kv}$);
- $V = 1$ and $V > 1$; $d = 16$;
- $C = R$; $R \ge 2I$ (the in-crossbar add) and $R < 2I$;
- $P_{proj} = 2$ (stream-bound); $N_{EXP} \in \{1, 4\}$; $N_E = 2d$;
- the largest: ViT-B/16 at 64×64 ($R_b B$ = 64 jobs).

Logs go in `v3/work/simv2/`. v3 runs once per gate, without values, and its outputs are cached there under v3's
commit.

## 7 Implementation phases

| phase | content | accept | worth on its own |
|---|---|---|---|
| A | the `core.py` fixes (§3.3); `timing.py`, `ledger.py`, `gemm.py`, `fc.py`; FC rows | G0; G1 GEMM; the 36 FC rows byte-identical | FC is off v3 |
| B (the risk) | `dimm.py` (QK, then PV), `softmax.py`, `head.py` → $T$ only | G1 per kernel; G2 on $T$ for the 54 builds, then the random heads | settles D1 early: exact, or a named list of the rules that need more |
| C | counts, `projectionEnd`, the path and busy time; attention rows | G2 complete; G3 | v2 feeds `run_all.sh` |
| D | switch `dse/{attn,fc}_rows.py`, `check_energy.py`, `config_table.py` and `breakdown.py` to v2. v3 stays for GATE 1/2, `vtr_dse.py` and `check_head_params.py` | G3; `f2_check` still green on v3 | the DSE is off the heavy engine |
| E (later; docs first, R6) | Azure-Lily: the head's mapping where the crossbar has no EXP / LOG (ADC, `identity` only) | its own doc, then its own gates | the paper's comparison |

Phase B comes right after the small phase A: it retires the main risk (exactness) with the least code.

## 8 Risks & decision gates

| risk | gate | response |
|---|---|---|
| R1: a rule needs more state than one line (the softmax's lane spread, the accumulator's group leader) | G2 on $T$, the 54 builds (phase B) | if exactness needs more than ~40 extra lines, stop and report the largest $|\Delta T|/T$ and whether any front moves; you choose exact or tolerant (D1) |
| R2: v2 drifts from the RTL after an RTL timing change | every RTL timing change re-runs GATE 2 (v3) and G2 (v2) | while v3 is the reference, a timing change edits both |
| R3: the critical path differs on ties | G2's path at 4 stages | you decide whether stage-level equality suffices, since the page shows 4 stages |
| R4: Azure-Lily built on rules that do not fit it | phase E starts only from a doc | the rules take their pass offsets from `CorePass`; the head's mapping is new work |

## 9 Decisions (yours)

| | question | recommended | alternative |
|---|---|---|---|
| D1 | fidelity of $T$ | exact equality with v3 on every DSE build: the fronts are 0.2–2 % apart | a tolerance (state it), which frees the rules to be coarser |
| D2 | v3's role | frozen as the RTL-pinned reference (GATE 1/2, `vtr_dse.py`, `check_head_params.py`) | retired, with GATE 2 moved elsewhere |
| D3 | the memory-model columns (`mem_bits_model`, `mem_max_words`, `mem_blocks_model`, `area_mem_model_mwta`, `mem_check`) | drop them: VPR is the reference (2026-10-26). The pages' memory note (`results_page.py` 40–42, `plot_dse.py` 61) goes too | a static memory inventory per kernel in v2 |
| D4 | values | `Core.run` only | none; or the head's values (the weight that v3 carries) |
| D5 | names | `core.py`'s style as you wrote it (snake_case attributes, camelCase functions) | CLAUDE.md's camelCase throughout |
| D6 | who writes which phase | you own the simulator (CLAUDE.md); I write phases A–B on your go and you take it from there | you write it from this doc |
