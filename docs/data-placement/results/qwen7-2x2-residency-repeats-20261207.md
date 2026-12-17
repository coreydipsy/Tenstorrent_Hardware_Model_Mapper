# Qwen2.5 7B 2x2 repeated residency timing study

The eight strict-admitted DRAM/L1 residency candidates for the paper-matched
2x2 weight identity were measured three times each under the same batch-1,
maximum-sequence-length-1024, 128-token prompt, 200-step traced-decode
workload. All 24 final invocations passed execution and trace replay. The
stock fabric preflight passed before the study and no heartbeat retry was
needed.

| Candidate | Median decode (ms) | Regret vs measured winner |
|---|---:|---:|
| `r_l1__a_l1__m_l1` | 29.46 | 0.00% |
| `r_dram__a_dram__m_l1` | 29.67 | 0.71% |
| `r_dram__a_l1__m_l1` | 29.73 | 0.92% |
| `r_dram__a_l1__m_dram` | 30.05 | 2.00% |
| `r_l1__a_dram__m_dram` | 30.12 | 2.24% |
| `r_dram__a_dram__m_dram` | 30.17 | 2.41% |
| `r_l1__a_dram__m_l1` | 30.35 | 3.02% |
| `r_l1__a_l1__m_dram` | 30.63 | 3.97% |

The profile-free analytical selector ranked `r_l1__a_dram__m_l1` first for
this exact model, mesh, and weight-placement identity. Its measured regret was
3.02%, within the five-percent target, although the measured winner was the
all-L1 candidate. This result is scoped to this workload/cell and is not
extrapolated to other meshes or models.

The compact machine-readable archive is
`experiments/placement_throughput/results/qwen7-2x2-residency-repeats-20261207-v1`.
