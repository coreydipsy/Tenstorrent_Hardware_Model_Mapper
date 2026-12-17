# Gemma 3 27B 2x2 residency capability matrix (2026-12-06)

All runs use the paper-matched weight sharding (attention `(0,1)`, MLP
`(1,0)`), batch 1, maximum sequence length 1024, tracing, and 200 decode
steps. Each row is a single capability run; timings are not yet a reliable
performance ranking and must be repeated under matched conditions.

| Residual | Attention | MLP | Result | Average decode |
|---|---|---|---|---:|
| DRAM | DRAM | DRAM | pass | 107.71 ms |
| L1 | DRAM | DRAM | pass | 106.83 ms |
| DRAM | L1 | DRAM | pass | 107.39 ms |
| DRAM | DRAM | L1 | pass | 106.14 ms |
| L1 | DRAM | L1 | pass | 103.48 ms |
| DRAM | L1 | L1 | pass | 105.58 ms |
| L1 | L1 | DRAM | pass | 106.31 ms |
| L1 | L1 | L1 | pass | 103.86 ms |

The requested activation residency was observed for every row across all 62
layers and 200 traced decode steps. Attention L1 currently means the
attention activation placement; QKV projection remains on the existing
DRAM-staged path. These results establish execution coverage, not numerical
equivalence to DRAM or a validated cost-model ranking.
