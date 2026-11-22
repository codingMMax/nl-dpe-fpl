#!/usr/bin/env python3
"""test_dsp_cycles.py — the cycle model of the hybrid and DSP-based heads (scripts/dsp_cycles.py, exp.md section 4)
against the heads simulated in iverilog: the DSP-only heads of 2026-11-10/11 (results/results.csv) and the Hybrid
head of 2026-11-16 (the projection kernel of the DPE-based head, the DSP DIMMs and softmax); and its domain.
Run: python3 tb/test_dsp_cycles.py  (one line per test, exit 1 on a failure)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import dsp_cycles  # noqa: E402

# (variant, n, d_model, d): simulated cycles, softmax starts; 128x64
SIM = {
    ("hybrid", 32, 64, 32): (736, [372]),          # 2026-11-16: tb/check_attention.py --variant hybrid (jetformer_150p)
    ("dsp", 128, 128, 64): (5700, [2732, 4216]),
    ("dsp", 128, 768, 64): (5703, [2735, 4219]),
    ("dsp", 256, 192, 64): (14869, [4837, 7345, 9853, 12361]),
    ("dsp", 256, 768, 64): (14871, [4839, 7347, 9855, 12363]),
    ("dsp", 32, 64, 32): (957, [593]),
    ("dsp", 128, 128, 16): (4440, [1472, 2956]),
}


def raises(fn, *a) -> bool:
    try:
        fn(*a)
    except ValueError:
        return True
    return False


def t_equal_to_the_simulated_heads():
    for (v, n, dm, d), (cyc, starts) in SIM.items():
        m = dsp_cycles.cycles(v, n, dm, d, 128, 64)
        assert m["cycles"] == cyc and m["softmax_starts"] == starts, (v, n, dm, d, m["cycles"], m["softmax_starts"])


def t_long_sequences():
    """exp.md D8: every sweep point is inside the domain, no score word is read before it arrives, and the cost of
    the deeper FIFOs over runs back to back stays under 3 %."""
    for R, C in ((128, 64), (512, 128)):
        for v in ("hybrid", "dsp"):
            last = 0
            for n in (128, 256, 512, 1024, 2048):
                m = dsp_cycles.cycles(v, n, 128, 64, R, C)
                assert m["starved"] == 0, (R, C, v, n, m["starved"])
                assert len(m["softmax_starts"]) == m["RB"] and m["cycles"] > last
                assert all(b - a >= m["run"] for a, b in zip(m["softmax_starts"], m["softmax_starts"][1:]))
                assert m["back_to_back"] <= m["cycles"] <= 1.03 * m["back_to_back"], (R, C, v, n)
                last = m["cycles"]
    assert raises(dsp_cycles.cycles, "dpe", 128, 128, 64, 128, 64)


# the core alone (tb/check_core.py), 128x64: (n, d, rate, rpc, spread): cycles, softmax starts, score slack.
# The first rows are the regression set's values of 2026-11-10; the n = 512 rows were simulated on 2026-11-13 after
# the deeper-FIFO change (exp.md D8) and are equal to what the model gave before those runs ended.
CORE = {
    (128, 64, 8, 0, 0): (3562, [594, 2078], 15),
    (256, 64, 8, 0, 0): (10682, [650, 3158, 5666, 8174], 15),
    (128, 16, 2, 0, 0): (3130, [162, 1646], 15),
    (512, 64, 8, 0, 0): (37217, [769, 5325, 9881, 14437, 18993, 23549, 28105, 32661], 22),
    (1024, 64, 8, 0, 0): (139439, [1007 + 8652 * r for r in range(16)], 36),
}
# n = 2048: the two runs were stopped on the user's word after two softmax runs (2026-11-13). What they recorded: the
# first three softmax starts (run 1 and run 2 wait for the lead: the runs are not back to back) and 256 O words, all
# equal to the reference.
CORE_2048_STARTS = {(8, 0): [1483, 18763, 36043]}


def t_core_alone_equal_to_the_simulated_cases():
    for (n, d, rate, rpc, spread), (cyc, starts, slack) in CORE.items():
        m = dsp_cycles.core_cycles(n, d, 128, 64, rate, rpc, spread)
        assert (m["cycles"], m["softmax_starts"], m["slack"]) == (cyc, starts, slack), (n, d, rate, m)
        assert m["starved"] == 0
    # the hybrid core without its run-0 lead at n = 512 reads scores before they arrive: the lead is needed
    z = dsp_cycles.mapping.core_sizes("hybrid", 512, 64, 8, 64, 4, 0)
    assert z["LEAD0"] == z["LEAD"] == 232
    late = dsp_cycles._sequence(z, 8, 64, lambda r: 8 + 10 * r)
    assert late["starved"] > 0


def t_later_runs_wait_for_the_lead_at_2048():
    for (rate, rpc), starts in CORE_2048_STARTS.items():
        m = dsp_cycles.core_cycles(2048, 64, 128, 64, rate, rpc)
        assert m["softmax_starts"][:3] == starts, (rate, m["softmax_starts"][:3])
        assert m["softmax_starts"][1] - m["softmax_starts"][0] > m["run"]      # a wait, not back to back
        assert m["starved"] == 0


# The heads with the output projection (tb/check_attention_o.py): cycles and the last Y word. DSP-only: 2026-11-13;
# Hybrid: 2026-11-16 (tb/check_attention_o.py --variant hybrid --NSEQ 32 --DM 96 --D 32, and the same with --R 512 --C 128).
HEAD_O = {
    ("dsp", 32, 64, 32, 128, 64): (1485, 1484),
    ("dsp", 32, 96, 32, 128, 64): (1454, 1453),    # three dsp_proj instances
    ("dsp", 128, 96, 32, 128, 64): (5804, 5803),   # two softmax runs: two passes of the output projection
    ("hybrid", 32, 96, 32, 128, 64): (1011, 1010),     # two column tiles
    ("hybrid", 32, 96, 32, 512, 128): (879, 878),      # one column tile; one word for each row of scores (WPR = 1)
}


def t_output_projection_equal_to_the_simulated_heads():
    for (v, n, dm, d, R, C), (cyc, last) in HEAD_O.items():
        m = dsp_cycles.cycles_o(v, n, dm, d, R, C)
        assert (m["cycles"], m["o_last_word"]) == (cyc, last), (v, n, dm, d, R, C, m["cycles"], m["o_last_word"])
        assert m["cycles"] > m["head_cycles"]
    # the added time does not increase with n (only the last softmax run adds time)
    for v in ("hybrid", "dsp"):
        add = [dsp_cycles.cycles_o(v, n, 768, 64, 128, 64) for n in (256, 512, 1024, 2048)]
        add = [m["cycles"] - m["head_cycles"] for m in add]
        assert max(add) - min(add) == 0, (v, add)


def t_dpe_head_with_the_output_projection():
    """dpe_cycles.attention_o: the legacy simulator for att_head, then the schedule of o_planes and gemm_top
    (tb/check_dpe_oproj.py checks the schedule against the RTL). The head alone must stay at its stage-1 value."""
    import dpe_cycles
    for name, R, C, head, total in (("bert_tiny", 128, 64, 3920, 4507), ("jetformer_150p", 128, 64, 796, 1099),
                                    ("bert_tiny", 512, 128, 3222, 4422)):
        m = dpe_cycles.attention_o(name, R, C)
        assert (m["head_cycles"], m["cycles"]) == (head, total), (name, R, C, m)
        assert m["rows"] == dsp_cycles.mapping.HEADS[name]["n"]
    # a wave that waits: 8 words from cycle 0, rows at 10, 20, ...; a second wave must wait for the first
    rows = dpe_cycles.o_schedule([0, 17], 8, 8, 8)
    assert rows[:8] == [10 + 10 * r for r in range(8)] and rows[8] == 98, rows[:9]


def t_structure():
    for v in ("hybrid", "dsp"):
        a, b = dsp_cycles.cycles(v, 128, 128, 64, 128, 64), dsp_cycles.cycles(v, 256, 128, 64, 128, 64)
        assert b["cycles"] > 2 * a["cycles"]                         # runs and key blocks both double
        assert len(b["softmax_starts"]) == b["RB"] == 4
        lo, hi = dsp_cycles.cycles(v, 128, 128, 64, 128, 64), dsp_cycles.cycles(v, 128, 768, 64, 128, 64)
        assert 0 <= hi["cycles"] - lo["cycles"] <= 8                 # d_model moves only an adder tree's depth
    # the hybrid head is the faster one at every simulated shape
    for (v, n, dm, d) in SIM:
        assert dsp_cycles.cycles("hybrid", n, dm, d, 128, 64)["cycles"] < dsp_cycles.cycles("dsp", n, dm, d, 128, 64)["cycles"]


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((k, f) for k, f in globals().items() if k.startswith("t_")):
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as e:
            fails += 1
            print(f"FAIL {name}: {e}")
    sys.exit(1 if fails else 0)
