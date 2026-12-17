# Gemma 3 27B 2x2 repeated residency timing study

This study measured all eight DRAM/L1 activation-residency combinations under
the paper-matched Gemma 3 27B configuration (attention weights
`intermediate_axis=0, model_axis=1`; MLP weights
`intermediate_axis=1, model_axis=0`).  Each candidate was run three times with
batch size 1, maximum sequence length 1024, a 128-token prompt, 200 traced
decode steps, and identical timing boundaries.  Runs were serialized under the
shared hardware lock.  The source-consistent run directory is
`experiments/placement_throughput/results/gemma3-2x2-residency-repeats-20261206-v2`.

All 24 invocations passed execution and completed without eager/trace or
hardware failures.  The one transient heartbeat failure in the earlier
attempt was not part of this source-consistent result set; its retry log is
preserved in the study directory.

| Candidate | Median decode (ms) | Regret vs measured winner |
|---|---:|---:|
| `r_l1__a_l1__m_l1` | 104.71 | 0.00% |
| `r_dram__a_dram__m_l1` | 105.36 | 0.62% |
| `r_l1__a_dram__m_l1` | 105.43 | 0.69% |
| `r_dram__a_l1__m_l1` | 105.81 | 1.05% |
| `r_l1__a_l1__m_dram` | 106.65 | 1.85% |
| `r_l1__a_dram__m_dram` | 106.86 | 2.05% |
| `r_dram__a_l1__m_dram` | 107.63 | 2.79% |
| `r_dram__a_dram__m_dram` | 107.73 | 2.88% |

The measured winner is the all-L1 activation policy.  Every candidate is within
the current five-percent ranking target on this workload, including the
all-DRAM fallback.  This is a repeated timing result for one model, mesh,
weight placement, and decode workload; it does not justify extrapolating the
ranking to other meshes, models, prefill lengths, or DP configurations.

The attention-L1 entries describe activation residency.  The existing
attention implementation still stages QKV through its DRAM-oriented
projection path; this study does not claim fully L1-resident QKV.

Post-study checks were run under the shared lock and both passed:

* stock `PhysicalDiscovery.PrintHostTopology` (exit 0);
* `/usr/local/bin/tt-smi -s` (exit 0).

Raw logs, manifests, prediction artifacts, and health outputs remain in the
study directory.  The machine-readable summary is `summary.json`.
