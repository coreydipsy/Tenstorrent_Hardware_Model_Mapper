# Llama 3.2 1B 1x4 joint placement smoke (2026-12-06)

This run validates automatic joint mesh/weight/local selection and pinned
runtime execution on the four-chip `1x4` mesh. It used the local
`/home/corey/models/Llama-3.2-1B-Instruct` checkpoint, batch 1, DP 1, trace
mode, host sampling, `max_seq_len=4096`, and a 128-token decode workload.
The profile-free analytical local selector was enabled with
`AUTO_SHARD_JOINT_SELECTION=1` and `AUTO_SHARD_INCLUDE_SHAPE_DRIVEN=1`.

## Result

The selector chose:

```text
mesh:       1x4
attention:  intermediate_axis=1, model_axis=None
MLP:        intermediate_axis=1, model_axis=None
local:      r_l1__a_dram__m_l1
profile:    none (analytical/profile-free)
predicted:  1638.842 ms
```

The demo passed on hardware. The observer saw the selected plan consistently
on all 16 decoder layers:

| Check | Observed |
|---|---:|
| Attention layers | 16/16 |
| MLP layers | 16/16 |
| QKV layers | 16/16 |
| Attention activation | DRAM |
| MLP activation | L1 |
| Residual activation | L1 |
| Eager/trace demo | pass |

The QKV projection remained on its existing DRAM-oriented path. The complete
observation is retained in the local generated study directory
`experiments/placement_throughput/generated/joint-llama32-1x4-shape-driven-20261206`;
converted weights and verbose hardware logs are intentionally not archived.

