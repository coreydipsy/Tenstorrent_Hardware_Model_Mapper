# Qwen2.5 7B 1x4 repeated residency timing study

The eight strict-admitted DRAM/L1 residency candidates for the paper-matched
1x4 weight identity were measured three times each under the same batch-1,
maximum-sequence-length-1024, 128-token prompt, 200-step traced-decode
workload. All 24 final invocations passed execution and trace replay. The
stock fabric preflight passed before the study and no retry was needed.

| Candidate | Median decode (ms) | Regret vs measured winner |
|---|---:|---:|
| `r_l1__a_dram__m_l1` | 23.72 | 0.00% |
| `r_l1__a_l1__m_l1` | 24.08 | 1.52% |
| `r_l1__a_l1__m_dram` | 24.17 | 1.90% |
| `r_dram__a_dram__m_dram` | 24.43 | 2.99% |
| `r_dram__a_dram__m_l1` | 24.43 | 2.99% |
| `r_dram__a_l1__m_l1` | 24.51 | 3.33% |
| `r_dram__a_l1__m_dram` | 24.53 | 3.41% |
| `r_l1__a_dram__m_dram` | 24.63 | 3.84% |

The profile-free analytical selector ranked `r_l1__a_dram__m_l1` first for
this exact model, mesh, and weight-placement identity. It was also the
measured winner, so selector regret was 0.00%. This ranking result is scoped
to this workload/cell and is not extrapolated to other meshes or models.

The compact machine-readable archive is
`experiments/placement_throughput/results/qwen7-1x4-residency-repeats-20261207-v2`.
