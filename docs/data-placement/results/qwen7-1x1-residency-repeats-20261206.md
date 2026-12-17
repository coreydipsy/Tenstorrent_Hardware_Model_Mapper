# Qwen2.5 7B 1x1 repeated residency timing study

The four currently strict-admitted residency candidates were each measured
three times under the same batch-1, maximum-sequence-length-1024, 128-token
prompt, 200-step traced-decode workload. All 12 final invocations passed
execution and trace replay; no retry or hardware failure was recorded.

| Candidate | Median decode (ms) | Regret vs measured winner |
|---|---:|---:|
| `r_dram__a_dram__m_l1` | 37.38 | 0.00% |
| `r_l1__a_dram__m_l1` | 37.53 | 0.40% |
| `r_l1__a_dram__m_dram` | 38.22 | 2.25% |
| `r_dram__a_dram__m_dram` | 38.34 | 2.57% |

The profile-free analytical selector ranked `r_l1__a_dram__m_l1` first for
this 1x1 weight-placement identity. Its measured regret was 0.40%, within the
five-percent target. Only four candidates were eligible for this strict
timing study; the remaining registered combinations are retained in the
compatibility matrix as unadmitted or experimental and were not silently
treated as timing failures.

The compact machine-readable archive is
`experiments/placement_throughput/results/qwen7-1x1-residency-repeats-20261206-v1`.
