# Llama 3.2 1B 1x1 repeated residency timing study

All eight DRAM/L1 residency combinations were measured three times under the
same batch-1, maximum-sequence-length-1024, 128-token prompt, 200-step traced
decode workload.  All 24 final invocations passed execution and trace replay.

| Candidate | Median decode (ms) | Regret vs measured winner |
|---|---:|---:|
| `r_l1__a_l1__m_l1` | 12.57 | 0.00% |
| `r_l1__a_dram__m_l1` | 12.73 | 1.27% |
| `r_dram__a_dram__m_l1` | 12.79 | 1.75% |
| `r_dram__a_l1__m_l1` | 12.83 | 2.07% |
| `r_dram__a_l1__m_dram` | 12.89 | 2.55% |
| `r_dram__a_dram__m_dram` | 12.93 | 2.86% |
| `r_l1__a_l1__m_dram` | 13.01 | 3.50% |
| `r_l1__a_dram__m_dram` | 13.10 | 4.22% |

The profile-free analytical selector ranked
`r_l1__a_dram__m_l1` first for the 1x1 candidate set.  Its measured regret was
1.27%, within the five-percent target.  The measured winner was all-L1; this
is a cell-level result rather than a universal preference for L1.

The first baseline invocation encountered the known e1-6 heartbeat failure
twice and succeeded on retry 3.  Those attempt-1 and attempt-2 logs are
preserved in the raw study directory and are classified as infrastructure
retries, not placement failures.

The machine-readable archive is
`experiments/placement_throughput/results/llama32-1x1-residency-repeats-20261206-v2`.
