# Qwen2.5-1.5B joint-plan census

This host-only census verifies the restricted joint-search space before
hardware timing. With DP fixed to one, the ranker retains every legal
cross-chip weight-sharding pair and all 27 independent residual/attention/MLP
local placement tuples:

| mesh | legal weight pairs | complete plans |
| --- | ---: | ---: |
| 1x1 | 1 | 27 |
| 1x2 | 4 | 108 |
| 1x4 | 2 | 45 |
| 2x2 | 18 | 486 |

The machine-readable result is
`qwen15-joint-plan-census-20261207.json`. These are enumeration counts, not
claims that every plan has already executed on hardware. Multi-chip timing is
currently blocked by the runtime/fabric environment documented in
`qwen15-1x2-joint-checkpoint-20261207.md`.
