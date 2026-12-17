# Llama 3.1 8B 1x4 joint placement smoke (2026-12-06)

This run validates automatic joint mesh/weight/local selection and pinned
runtime execution on a four-chip `1x4` mesh using
`/home/corey/models/Llama-3.1-8B-Instruct`. It used batch 1, DP 1, trace mode,
host sampling, `max_seq_len=4096`, and a 128-token decode workload. The
profile-free analytical local selector was enabled with
`AUTO_SHARD_JOINT_SELECTION=1` and `AUTO_SHARD_INCLUDE_SHAPE_DRIVEN=1`.

## Result

```text
mesh:       1x4
attention:  intermediate_axis=1, model_axis=None
MLP:        intermediate_axis=1, model_axis=None
local:      r_l1__a_dram__m_l1
profile:    none (analytical/profile-free)
predicted:  3569.028 ms
```

The demo passed on hardware, and the complete selected plan was observed on
all 32 decoder layers:

| Check | Observed |
|---|---:|
| Attention layers | 32/32 |
| MLP layers | 32/32 |
| QKV layers | 32/32 |
| Attention activation | DRAM |
| MLP activation | L1 |
| Residual activation | L1 |
| Eager/trace demo | pass |

QKV remained on the existing DRAM-oriented projection path. The full observer
output is retained in
`experiments/placement_throughput/generated/joint-llama31-1x4-shape-driven-20261206`;
converted weights and verbose hardware logs are not archived.

