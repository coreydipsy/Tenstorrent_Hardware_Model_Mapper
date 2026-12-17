# Mixed-role shape-driven sweep: Llama 3.2-1B on N150

Capability-study admission covered the all-DRAM baseline and all seven
non-baseline DRAM/L1 role combinations at prompt lengths 128 and 2048.

| Candidate | Execution | Placement | Eager/trace | Worst PCC | Worst NRMSE |
|---|---|---|---|---:|---:|
| `r_dram__a_dram__m_dram` | pass | pass | exact | 1.000000 | 0.000000 |
| `r_auto__a_dram__m_dram` | pass | pass | exact | 1.000000 | 0.000000 |
| `r_dram__a_dram__m_auto` | pass | pass | exact | 0.991202 | 0.132610 |
| `r_dram__a_auto__m_dram` | pass | pass | exact | 0.989458 | 0.145186 |
| `r_dram__a_auto__m_auto` | pass | pass | exact | 0.992707 | 0.120838 |
| `r_auto__a_dram__m_auto` | pass | pass | exact | 0.991202 | 0.132610 |
| `r_auto__a_auto__m_dram` | pass | pass | exact | 0.989458 | 0.145186 |
| `r_auto__a_auto__m_auto` | pass | pass | exact | 0.992707 | 0.120838 |

Every requested L1 layout was observed on all layers, and trace replay matched
eager output exactly. The L1 candidates remain execution passes with numerical
observations relative to DRAM; no candidate was rejected solely because of
those comparator values in this capability study.

The run used one N150 device, so the result is independent of the separate
multi-chip Ethernet-heartbeat failure. Raw artifacts are in
`/tmp/mixed-role-llama32-n150-20261206-v1`; converted weights and tensor caches
are excluded from repository evidence.
