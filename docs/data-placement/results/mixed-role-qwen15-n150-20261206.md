# Mixed-role shape-driven sweep: Qwen2.5-1.5B on N150

This capability study ran the DRAM baseline and five shape-driven mixed-role
candidates at prompt lengths 128 and 2048. It used the capability-study mode,
which preserves execution and placement evidence even when a candidate differs
numerically from the DRAM comparator.

| Candidate | Execution | Placement | Eager/trace | Worst PCC | Worst NRMSE |
|---|---|---|---|---:|---:|
| `r_dram__a_dram__m_dram` | pass | pass | exact | 1.000000 | 0.000000 |
| `r_auto__a_dram__m_dram` | pass | pass | exact | 1.000000 | 0.000000 |
| `r_dram__a_auto__m_dram` | pass | pass | exact | 0.979135 | 0.205239 |
| `r_dram__a_auto__m_auto` | pass | pass | exact | 0.975636 | 0.220684 |
| `r_auto__a_dram__m_auto` | pass | pass | exact | 0.967798 | 0.260661 |
| `r_auto__a_auto__m_dram` | pass | pass | exact | 0.979135 | 0.205239 |
| `r_dram__a_dram__m_auto` | pass | pass | exact | 0.967798 | 0.260661 |
| `r_auto__a_auto__m_auto` | pass | pass | exact | 0.975635 | 0.220684 |

The requested L1 layouts and shape-driven projection plans were observed on all
layers for every candidate. Trace replay matched the corresponding eager
outputs exactly. The four candidates with attention and/or MLP L1 execution
show DRAM-relative numerical discrepancies, but these are execution passes and
remain available for independent-reference and model-quality evaluation; DRAM
is not treated as ground truth.

The study was run on a single N150 device, so it avoids the separate 1x4
Ethernet-heartbeat failure recorded in the corresponding multi-chip study.
The raw study directory is `/tmp/mixed-role-qwen15-n150-20261206-v2`; converted
weights and tensor caches are not part of the repository evidence.
