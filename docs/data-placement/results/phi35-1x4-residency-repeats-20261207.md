# Phi-3.5-mini 1x4 repeated residency timing study

All eight strict-admitted DRAM/L1 residency candidates for the paper-matched
1x4 weight identity were measured three times each under the same batch-1,
maximum-sequence-length-1024, 128-token prompt, 200-step traced-decode
workload. All 24 final invocations passed execution and trace replay. The
stock fabric preflight passed before the study and no retry was needed.

| Candidate | Median decode (ms) | Regret vs measured winner |
|---|---:|---:|
| `r_l1__a_l1__m_l1` | 20.01 | 0.00% |
| `r_l1__a_dram__m_l1` | 20.16 | 0.75% |
| `r_l1__a_l1__m_dram` | 20.18 | 0.85% |
| `r_dram__a_l1__m_l1` | 20.56 | 2.75% |
| `r_dram__a_l1__m_dram` | 20.66 | 3.25% |
| `r_l1__a_dram__m_dram` | 20.45 | 2.20% |
| `r_dram__a_dram__m_l1` | 20.46 | 2.25% |
| `r_dram__a_dram__m_dram` | 20.81 | 4.00% |

The profile-free analytical selector ranked `r_l1__a_dram__m_l1` first for
this exact model, mesh, and weight-placement identity. Its measured regret was
0.75%, within the five-percent target. This result is scoped to this
workload/cell and is not extrapolated to other meshes or models.

The compact machine-readable archive is
`experiments/placement_throughput/results/phi35-1x4-residency-repeats-20261207-v1`.
