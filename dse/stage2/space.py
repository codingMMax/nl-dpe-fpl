"""space.py — DSE stage 2's fixed inputs (dse/stage2/PLAN.md "Fixed inputs"), defined once. Each step's script imports
them from here; a step adds its inputs when its script needs them."""

GRID = 317                              # the FPGA is GRID x GRID cells: an interior of GRID - 2 a side, I/O around it
LEVELS = (5, 10, 15, 20, 25)            # the target share of the interior cells given to DPE tiles, in %
# (R, C): the top 5 of stage 1's cross-family ADP ranking, in its order (dse/space.py CONFIGS holds all nine)
TILES = [(512, 64), (256, 64), (256, 128), (512, 128), (128, 64)]
# the column pattern of stage 1's template without its DPE column: one memory and one DSP column per PERIOD columns
MEM_START, DSP_START, PERIOD = 2, 6, 16
# the flexibility benchmarks (VTR's vtr_flow/benchmarks/verilog/<name>.v) and the CLBs each was projected to take on
# our arch before step 2 measured it (PLAN.md, the gate to step 3)
BENCHMARKS = ("LU32PEEng", "mcml", "LU64PEEng", "stereovision2")
CLB_ESTIMATE = {"LU32PEEng": 5600, "mcml": 5000, "LU64PEEng": 11000, "stereovision2": 1300}
DSP_BENCHMARK = "stereovision2"         # the multiplier-heavy one: it must use DSPs
