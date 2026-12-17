# Gemma 3 27B 1x4 residency ranking (24 repetitions)

This study used the paper-matched 1x4 weight placement, batch 1, prompt 128,
maximum sequence length 1024, 200 traced decode steps, and three repetitions
per candidate. The original all-DRAM candidate was measured in the same queue.

| Candidate | Median decode (ms) | Improvement vs all-DRAM | CV |
| --- | ---: | ---: | ---: |
| `r_dram__a_dram__m_dram` | 85.57 | 0.00% | 0.382% |
| `r_dram__a_l1__m_dram` | 85.37 | 0.23% | 0.289% |
| `r_l1__a_l1__m_dram` | 84.77 | 0.93% | 0.116% |
| `r_dram__a_l1__m_l1` | 84.43 | 1.33% | 0.256% |
| `r_dram__a_dram__m_l1` | 84.74 | 0.97% | 0.188% |
| `r_l1__a_dram__m_l1` | 83.74 | 2.14% | 0.164% |
| `r_l1__a_dram__m_dram` | 84.57 | 1.17% | 0.342% |
| `r_l1__a_l1__m_l1` | 83.52 | 2.40% | 0.108% |

Measured winner: `r_l1__a_l1__m_l1`. The measured spread is 2.05 ms (2.45%),
so this cell has limited headroom and a 5% regret target alone is not a strong
discriminator. The unchanged analytical model predicted
`r_l1__a_dram__m_l1`; Spearman correlation is 0.602, predicted top-1 is not
exact, and predicted top-3 overlaps measured top-3 in two candidates.

The summary retains the full predicted ranking, timing samples, variability,
baseline-relative improvements, and preserved analytical predictions in
`experiments/placement_throughput/results/gemma3-1x4-residency-repeats-20261207-v4/summary.json`.
The first ARC startup failure and successful retry remain in `results.json`;
no failed record was discarded. Post-run topology preflight passed at
`experiments/placement_throughput/results/preflight-gemma3-1x4-residency-repeats-20261207-v4/preflight.json`.

This is evidence for the eight interleaved residency choices only. It does not
validate the newly exposed shape-driven core-sharded candidates; those are the
next hardware coverage target under the revised 27-combination milestone.
