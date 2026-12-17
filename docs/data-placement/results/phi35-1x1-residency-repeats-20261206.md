# Phi-3.5-mini 1x1 repeated residency timing study

All eight DRAM/L1 residency combinations were measured three times under the
same batch-1, maximum-sequence-length-1024, 128-token prompt, 200-step traced
decode workload.  All 24 invocations passed execution and trace replay.

| Candidate | Median decode (ms) | Regret vs measured winner |
|---|---:|---:|
| `r_l1__a_l1__m_l1` | 27.48 | 0.00% |
| `r_l1__a_dram__m_l1` | 27.56 | 0.29% |
| `r_dram__a_dram__m_l1` | 27.76 | 1.02% |
| `r_dram__a_l1__m_l1` | 27.86 | 1.38% |
| `r_l1__a_l1__m_dram` | 28.12 | 2.33% |
| `r_l1__a_dram__m_dram` | 28.12 | 2.33% |
| `r_dram__a_dram__m_dram` | 28.26 | 2.84% |
| `r_dram__a_l1__m_dram` | 28.33 | 3.09% |

The profile-free analytical selector ranked
`r_l1__a_dram__m_l1` first for the 1x1 candidate set.  Its measured regret was
0.29%, within the five-percent target.  The measured winner was all-L1; this
is a cell-level ranking result, not a universal claim that L1 is faster.

The machine-readable archive is
`experiments/placement_throughput/results/phi35-1x1-residency-repeats-20261206-v1`.
