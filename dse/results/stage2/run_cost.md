# Step 2: the cost of one run

Written by `dse/stage2/run_flex.py`. Step 3 has 312 runs.

- **The timed run:** LU64PEEng, the benchmark with the most CLBs, on `original.xml` with seed 11: Fmax 12.3 MHz.
- **Time:** 2849 s (47 min) of VPR, from packing to the final timing.
- **Peak memory:** 13.1 GiB.
- **Step 3, when this was written:** 311 runs left. The memory budget of 96 GiB holds 5 at once at 16.3 GiB a run, so about 49 h if every run took as long as this one. The smaller benchmarks should take less.
