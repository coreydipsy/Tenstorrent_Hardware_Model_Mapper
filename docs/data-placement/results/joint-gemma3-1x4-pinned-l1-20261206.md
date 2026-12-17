# Gemma 3 27B 1x4 pinned shape-driven L1 smoke (2026-12-06)

This is a capability check of the complete joint execution path, not an
automatic ranking claim. The run pinned the profile-free candidate
`r_auto__a_dram__m_auto` on the same Gemma 3 27B 1x4 setup documented in the
automatic smoke result.

## Result

The pinned plan executed successfully on all 62 decoder layers:

| Check | Observed |
|---|---:|
| Attention layers | 62/62 |
| MLP layers | 62/62 |
| QKV layers | 62/62 |
| Residual activation | L1 |
| Attention activation | DRAM |
| MLP activation | L1 |
| MLP auto grid | `(6, 7)` |
| MLP estimated tensor peak | 17,408 bytes/core |
| Eager/trace demo | pass |

The QKV projection remained DRAM-resident and used the existing non-fused
Gemma cache-update path. This establishes that the model-name alias,
non-fused scope, profile-free structural admission, and runtime plan pinning
work together. The automatic selector still correctly remains free to choose
the DRAM baseline when its analytical local correction predicts that L1 is not
faster.

The full observer output is retained in
`experiments/placement_throughput/generated/joint-gemma3-1x4-pinned-auto-20261206-v2`;
converted weights and verbose logs are not archived.

