# sim — the simulator

A light cost model of workloads on crossbar fabrics: easy to extend to new operators and larger workloads, and within
10–15 % of the RTL's cycles rather than equal to them (the decision of 2026-10-28; the earlier simulator, `legacy/`,
is RTL-exact and RTL-shaped, and it priced the published results).

| file | what it is |
|---|---|
| `core.py` | `Core(config, rows, cols)`: one crossbar from a platform JSON (`nl_dpe.json`, `azure_lily.json`): its components, areas, per-event energies, the ACAM modes, `program` / `run` for values. `CorePass(core, used_rows)`: one pass, `pass_cycles` (load, fire, drain, interval) and `pass_energy_pj` (cells, ACAM, buffers, port traffic). `tile_shape` / `footprint`: the crossbar tile in CLB cells |
| `kernel.py` | the operators mapped onto the fabric. A kernel maps itself in `__init__` and says what one unit of its work costs: `latency` (one unit alone), `interval` (between two units back to back), `unit_energy_pj()` (by part), `crossbars`; `cycles(n)`, `energy_pj(n)` for n units. GEMM (a token through $V \times H$ tiles), DIMM (a job of $M \times N$ log-domain products over $K$), Softmax (a tile of $M \times B_{kv}$ scores, online over the blocks), Rescale (a block's rescale-and-add, plus the epilogue per run) |
| `schedule.py` | `Schedule([Stage(name, kernel, units, needs)])`: when each unit runs. A unit starts an `interval` after its stage's previous unit and once every unit it needs is far enough: `start(u) = max(start(u−1) + interval, dep.start + dep.first_out)`, `finish(u) = max(start(u) + latency, dep.finish + tail)`. A kernel without `first_out` / `tail` hands over whole units. `T`, `path` (the critical path per stage, summing to T), `busy`, `energy_pj` |
| `utils.py` | `ceilDiv`, `clog2` |
| `tests/` | `testCore.py` (Core against the legacy platform layer and the tile rule), `testSchedule.py` (the rule, the hand-off, credits, invariants on random workloads, errors) |
| `legacy/` | the earlier simulator: one behavior model per RTL module, values + cycles + counts from one execution (`legacy/simulator.md`, `legacy/README.md`); its tests `python3 sim/legacy/f2_check.py`. `dse/run_all.sh` prices the published results with it |

Every cycle count comes from three rules of `Kernel`, never from an RTL latency: `passes(xbar, n)` (n passes back to
back on one crossbar group: $10(n-1) + 18$ at $P = 8$ planes), `tree(inputs)` (one adder level per cycle), `stream(bytes,
width)` (one word per cycle through a port).

## Using it

```python
import sys; sys.path.insert(0, "sim")
from core import Core
from kernel import GEMM, DIMM, Softmax, Rescale
from schedule import Schedule, Stage, Delay

core = Core("nl_dpe", rows=128, cols=64)
g = GEMM(core, 768, 64)                       # one token of a 768 -> 64 projection: 6 row tiles, 1 column tile
g.latency, g.interval, g.cycles(256), g.energy_pj(256)["total"], g.crossbars

q, log_q = GEMM(core, 768, 64), GEMM(core, 64, 64, "log")
s = Schedule([Stage("q", q, 256), Stage("log_q", log_q, 256, needs=lambda t: [("q", t)])])
s.T, s.path, s.busy, s.energy_pj
```

`dse/price.py` builds one attention head as eleven stages (the Q, K, V projections token by token, their LOG
conversions, then per (run, key block) job $QK^\top$, the softmax, $PV$ and the rescale, and one epilogue per run) and
prices the 90 DSE builds; `bash dse/smoke.sh` runs it against the frozen tables.

## Where it stands against the legacy simulator (2026-11-03)

On the 90 DSE builds, with VTR's area and Fmax kept: FC cycles 4–5 % lower (one pass of 18 cycles plus the adder tree;
the legacy counts one cycle more), attention cycles −7.9 % to +12.6 % (ViT-B/16 and DeiT-T at $C = 64$ faster, since
the DIMM job misses about 20 cycles the RTL spends; JetFormer-150P slower, the store-and-forward hand-off: no kernel
defines `first_out` / `tail` yet), energy within 0.3 %. Every Pareto front is the same set of configs; one order swap
inside the cross-family ADP front between 512×128 and 128×64, which were tied (`dse/show.py dse/results --against
work/smoke/results` after the smoke).

Not in `sim/` yet: an area model (the DSE rows keep the legacy's area: VPR's counts × the tile rule), the streamed
hand-off numbers per kernel, and the operators of a full encoder layer (LayerNorm, GELU, the residual add, the output
projection).
