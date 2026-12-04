# Attention: crossbar configs side by side

Per head, the geometric mean over the six heads (`dse/config_table.py`; definitions in `dse/docs/experiment.md` §9.3).

## 1. The chain, relative to 128×64

Every column is relative to 128×64 (the best ADP of the table unless `--ref` names another), and the columns multiply
exactly: latency = cycles ÷ Fmax, ADP = area × latency, EDAP = energy × ADP. Lower is better, except Fmax.

| config | area | cycles | Fmax | latency = cycles ÷ Fmax | ADP = area × latency | energy | EDAP = energy × ADP |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64×64 | 1.04 | 1.00 | 0.95 | 1.05 | 1.10 | 1.14 | 1.25 |
| 128×64 | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** | 1.00 | **1.00** |
| 256×64 | 1.04 | 1.00 | 1.02 | 0.98 | 1.02 | 1.05 | 1.07 |
| 512×64 | 1.13 | 1.00 | 1.04 | 0.96 | 1.08 | 1.17 | 1.26 |
| 128×128 | 1.93 | 0.75 | 0.89 | 0.84 | 1.62 | 1.19 | 1.93 |
| 256×128 | 1.82 | 0.75 | 0.93 | 0.80 | 1.46 | 1.09 | 1.58 |
| 512×128 | 1.85 | 0.75 | 0.91 | 0.82 | 1.52 | 1.21 | 1.84 |
| 256×256 | 3.70 | 0.58 | 0.72 | 0.82 | 3.01 | 1.31 | 3.94 |
| 512×256 | 3.55 | 0.58 | 0.75 | 0.78 | 2.76 | 1.28 | 3.54 |

## 2. What is inside

Area: VPR counts (crossbar tiles, CLBs, BRAM blocks at 2 cells). Energy: the priced ledger. Cycles: the head's critical
path by kind (the chain of waits that set the head's done; its segments add up to T exactly): DPE load = a pass's
input burst, DPE compute = the bit-slices, the shift-accumulate, the ACAM and the hand-overs, DPE drain = the first
output word and the drain words a consumer takes, stream = a port's words or a FIFO read one word per cycle (the pre-bit-plane
paths between modules), logic = every other named latency. Fmax: VTR, the mean of seeds {11, 13, 17}. The parts are
geometric means too, so they come close to their total but do not add up to it exactly.

| config | crossbar mm² | CLB mm² | BRAM mm² | area mm² | energy nJ | DPE load cyc | DPE compute cyc | DPE drain cyc | stream cyc | logic cyc | cycles T | Fmax MHz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64×64 | 2.3 | 31.3 | 1.2 | 34.8 | 673 | 318 | 2,830 | 193 | 133 | 651 | 4,433 | 103 |
| 128×64 | 2.2 | 30.0 | 1.2 | 33.4 | 590 | 318 | 2,830 | 193 | 133 | 648 | 4,431 | 108 |
| 256×64 | 3.6 | 30.0 | 1.2 | 34.8 | 620 | 323 | 2,884 | 178 | 133 | 608 | 4,429 | 110 |
| 512×64 | 6.4 | 30.0 | 1.2 | 37.7 | 688 | 323 | 2,884 | 178 | 133 | 608 | 4,429 | 113 |
| 128×128 | 4.3 | 58.4 | 1.6 | 64.4 | 701 | 142 | 1,266 | 39 | 27 | 1,299 | 3,302 | 96 |
| 256×128 | 5.3 | 53.7 | 1.6 | 60.7 | 641 | 142 | 1,266 | 39 | 27 | 1,299 | 3,302 | 101 |
| 512×128 | 6.3 | 53.9 | 1.7 | 61.9 | 711 | 142 | 1,266 | 39 | 27 | 1,299 | 3,301 | 98 |
| 256×256 | 8.9 | 112.2 | 2.5 | 123.6 | 772 | 161 | 1,434 | 46 | 81 | 607 | 2,583 | 77 |
| 512×256 | 12.7 | 103.4 | 2.5 | 118.6 | 757 | 161 | 1,434 | 46 | 81 | 607 | 2,583 | 81 |

## 3. The critical path as shares of T

By kind, by module (the module whose wait the cycle is: the projections gemm, the QK and PV DIMMs, the online
softmax sm, the accumulator acc, the controller), then by stage (GEMM = gemm with the controller's start, QK^T = qk,
softmax = sm with the accumulator acc, PV = pv). Each share is the geometric mean over the six heads, scaled to
100 %; a share that is 0 on a head has a geometric mean of 0. A cycle that two inputs set together is charged to the
first the model names (a tie).

| config | T | DPE load | DPE compute | DPE drain | stream | logic | gemm | qk | sm | pv | acc | ctrl | GEMM | QK^T | softmax | PV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64×64 | 4,433 | 8 % | 69 % | 5 % | 3 % | 16 % | 14 % | 66 % | 8 % | 4 % | 7 % | 0 % | 14 % | 65 % | 17 % | 4 % |
| 128×64 | 4,431 | 8 % | 69 % | 5 % | 3 % | 16 % | 14 % | 66 % | 8 % | 4 % | 7 % | 0 % | 14 % | 65 % | 17 % | 4 % |
| 256×64 | 4,429 | 8 % | 70 % | 4 % | 3 % | 15 % | 17 % | 63 % | 8 % | 4 % | 7 % | 0 % | 17 % | 62 % | 17 % | 4 % |
| 512×64 | 4,429 | 8 % | 70 % | 4 % | 3 % | 15 % | 17 % | 63 % | 8 % | 4 % | 7 % | 0 % | 17 % | 62 % | 17 % | 4 % |
| 128×128 | 3,302 | 5 % | 46 % | 1 % | 1 % | 47 % | 39 % | 15 % | 1 % | 0 % | 45 % | 0 % | 37 % | 14 % | 48 % | 0 % |
| 256×128 | 3,302 | 5 % | 46 % | 1 % | 1 % | 47 % | 39 % | 15 % | 1 % | 0 % | 45 % | 0 % | 37 % | 14 % | 48 % | 0 % |
| 512×128 | 3,301 | 5 % | 46 % | 1 % | 1 % | 47 % | 39 % | 15 % | 1 % | 0 % | 45 % | 0 % | 37 % | 14 % | 48 % | 0 % |
| 256×256 | 2,583 | 7 % | 62 % | 2 % | 3 % | 26 % | 64 % | 12 % | 4 % | 0 % | 20 % | 0 % | 56 % | 10 % | 34 % | 0 % |
| 512×256 | 2,583 | 7 % | 62 % | 2 % | 3 % | 26 % | 64 % | 12 % | 4 % | 0 % | 20 % | 0 % | 56 % | 10 % | 34 % | 0 % |

**Per head at 128×64** (shares of T: by kind, then by module)

| head | T | DPE load | DPE compute | DPE drain | stream | logic | gemm | qk | sm | pv | acc | ctrl | GEMM | QK^T | softmax | PV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ViT-B/16 | 12,554 | 9 % | 77 % | 5 % | 0 % | 10 % | 3 % | 94 % | 1 % | 0 % | 2 % | 0 % | 3 % | 94 % | 2 % | 0 % |
| DeiT-T | 12,545 | 9 % | 78 % | 4 % | 0 % | 8 % | 5 % | 92 % | 1 % | 0 % | 2 % | 0 % | 5 % | 92 % | 2 % | 0 % |
| BERT-base | 3,930 | 6 % | 53 % | 5 % | 15 % | 20 % | 10 % | 44 % | 26 % | 11 % | 9 % | 0 % | 10 % | 44 % | 35 % | 11 % |
| BERT-Tiny | 3,920 | 7 % | 59 % | 4 % | 15 % | 16 % | 16 % | 38 % | 26 % | 11 % | 9 % | 0 % | 16 % | 38 % | 35 % | 11 % |
| JetFormer-150P | 796 | 7 % | 61 % | 5 % | 4 % | 23 % | 40 % | 30 % | 7 % | 6 % | 17 % | 0 % | 41 % | 30 % | 23 % | 6 % |
| JetFormer-JetClass | 3,919 | 7 % | 59 % | 4 % | 15 % | 16 % | 16 % | 38 % | 26 % | 11 % | 9 % | 0 % | 16 % | 38 % | 35 % | 11 % |

**Per head at 128×128** (shares of T: by kind, then by module)

| head | T | DPE load | DPE compute | DPE drain | stream | logic | gemm | qk | sm | pv | acc | ctrl | GEMM | QK^T | softmax | PV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ViT-B/16 | 7,769 | 2 % | 19 % | 0 % | 0 % | 78 % | 17 % | 5 % | 0 % | 0 % | 78 % | 0 % | 17 % | 5 % | 78 % | 0 % |
| DeiT-T | 7,767 | 2 % | 19 % | 0 % | 0 % | 78 % | 17 % | 5 % | 0 % | 0 % | 78 % | 0 % | 17 % | 5 % | 78 % | 0 % |
| BERT-base | 3,225 | 5 % | 45 % | 1 % | 1 % | 48 % | 40 % | 12 % | 0 % | 0 % | 47 % | 0 % | 40 % | 12 % | 48 % | 0 % |
| BERT-Tiny | 3,222 | 5 % | 45 % | 1 % | 1 % | 48 % | 40 % | 12 % | 0 % | 0 % | 47 % | 0 % | 40 % | 12 % | 48 % | 0 % |
| JetFormer-150P | 666 | 6 % | 57 % | 8 % | 5 % | 25 % | 48 % | 15 % | 5 % | 7 % | 24 % | 0 % | 48 % | 15 % | 29 % | 7 % |
| JetFormer-JetClass | 3,104 | 9 % | 77 % | 3 % | 1 % | 11 % | 41 % | 48 % | 3 % | 2 % | 6 % | 0 % | 41 % | 48 % | 10 % | 2 % |

## 4. FC: the critical path by kind

One pass per row (the load of min(R, K) rows, the slices, the first drain word, the tree and the serializer, the
output words on the port); the geometric mean over the four shapes of each share, scaled to 100 %.

| config | T (geomean) | DPE load | DPE compute | DPE drain | stream | logic |
|---|---:|---:|---:|---:|---:|---:|
| 64×64 | 22 | 5 % | 36 % | 5 % | 36 % | 19 % |
| 128×64 | 21 | 5 % | 38 % | 5 % | 38 % | 15 % |
| 256×64 | 20 | 5 % | 40 % | 5 % | 40 % | 10 % |
| 512×64 | 19 | 5 % | 41 % | 5 % | 41 % | 7 % |
| 128×128 | 21 | 5 % | 38 % | 5 % | 38 % | 15 % |
| 256×128 | 20 | 5 % | 40 % | 5 % | 40 % | 10 % |
| 512×128 | 19 | 5 % | 41 % | 5 % | 41 % | 7 % |
| 256×256 | 20 | 5 % | 40 % | 5 % | 40 % | 10 % |
| 512×256 | 19 | 5 % | 41 % | 5 % | 41 % | 7 % |
