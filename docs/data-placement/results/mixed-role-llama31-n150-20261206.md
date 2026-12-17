# Mixed-role shape-driven sweep: Llama 3.1-8B on N150

Capability-study admission covered the all-DRAM baseline and all seven
non-baseline DRAM/L1 role combinations at prompt lengths 128 and 2048.

| Candidate | Execution | Placement | Eager/trace | Worst PCC | Worst NRMSE |
|---|---|---|---|---:|---:|
| `r_dram__a_dram__m_dram` | pass | pass | exact | 1.000000 | 0.000000 |
| `r_auto__a_dram__m_dram` | pass | pass | exact | 1.000000 | 0.000000 |
| `r_dram__a_dram__m_auto` | pass | pass | exact | 0.862342 | 0.523330 |
| `r_dram__a_auto__m_dram` | pass | pass | exact | 0.862752 | 0.526381 |
| `r_dram__a_auto__m_auto` | pass | pass | exact | 0.839743 | 0.567372 |
| `r_auto__a_dram__m_auto` | pass | pass | exact | 0.862342 | 0.523330 |
| `r_auto__a_auto__m_dram` | pass | pass | exact | 0.862752 | 0.526381 |
| `r_auto__a_auto__m_auto` | pass | pass | exact | 0.839743 | 0.567372 |

Every requested L1 layout was observed on all layers, and trace replay matched
eager output exactly. L1 candidates remain execution passes with numerical
observations relative to DRAM; no candidate was rejected solely because of
those comparator values in this capability study.

The run used one N150 device. Raw artifacts are in
`/tmp/mixed-role-llama31-n150-20261206-v1`; converted weights and tensor caches
are excluded from repository evidence.
