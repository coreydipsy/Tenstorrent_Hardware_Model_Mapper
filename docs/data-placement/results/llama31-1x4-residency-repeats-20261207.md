# Llama 3.1 8B 1x4 repeated residency timing study

The six currently strict-admitted DRAM/L1 residency candidates for the
paper-matched 1x4 weight identity were measured three times each under the
same batch-1, maximum-sequence-length-1024, 128-token prompt, 200-step
traced-decode workload. All 18 final invocations passed execution and trace
replay. The stock fabric preflight passed before the study and no retry was
needed.

| Candidate | Median decode (ms) | Regret vs measured winner |
|---|---:|---:|
| `r_l1__a_l1__m_l1` | 27.85 | 0.00% |
| `r_l1__a_dram__m_l1` | 27.93 | 0.29% |
| `r_l1__a_dram__m_dram` | 28.48 | 2.26% |
| `r_dram__a_l1__m_dram` | 28.72 | 3.12% |
| `r_dram__a_l1__m_l1` | 28.75 | 3.23% |
| `r_l1__a_l1__m_dram` | 29.34 | 5.35% |

The profile-free analytical selector ranked `r_l1__a_dram__m_l1` first for
this exact model, mesh, and weight-placement identity. Its measured regret was
0.29%, within the five-percent target. The two other basic residency names
remain outside the current strict profile-free set and are preserved as
pre-device exclusions in the study archive; no numerical threshold was
changed.

The compact machine-readable archive is
`experiments/placement_throughput/results/llama31-1x4-residency-repeats-20261207-v3`.
