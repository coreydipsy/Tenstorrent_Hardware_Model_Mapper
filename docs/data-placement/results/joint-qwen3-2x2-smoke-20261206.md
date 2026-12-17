# Qwen3-8B 2x2 joint placement smoke (2026-12-06)

This run validates the complete pre-device joint selector and the pinned
runtime plan on the four-chip `N150x4` mesh. It used the local checkpoint
`/home/corey/models/Qwen3-8B`, batch 1, DP 1, trace mode, host sampling,
`max_seq_len=4096`, and a 128-token decode workload. No latency profile was
used; the profile-free analytical local selector was enabled with
`AUTO_SHARD_JOINT_SELECTION=1` and `AUTO_SHARD_INCLUDE_SHAPE_DRIVEN=1`.

## Result

The selector chose:

```text
mesh:       2x2
attention:  intermediate_axis=1, model_axis=None
MLP:        intermediate_axis=1, model_axis=None
local:      r_l1__a_dram__m_l1
profile:    none (analytical/profile-free)
predicted:  4635.482 ms
```

The demo passed on hardware. The observer saw the selected attention and MLP
weight placements and the selected local policy on all 36 decoder layers:

| Check | Observed |
|---|---:|
| Attention layers | 36/36 |
| MLP layers | 36/36 |
| QKV layers | 36/36 |
| Attention activation | DRAM |
| MLP activation | L1 |
| Residual activation | L1 |
| Eager/trace demo | pass |

The QKV projection remained on its existing DRAM path, as required by the
selected policy. The complete observation is retained in the local generated
study directory (the converted-weight cache and verbose log are intentionally
not part of the repository archive).

## Scope boundary

A four-token smoke on the same model selected the DRAM analytical fallback,
because the local selector intentionally requires the validated timed-history
domain (the 128-token decode workload). That was a scope fallback, not an
execution failure. The 128-token rerun exercised automatic local selection and
confirmed that the selected plan is propagated consistently through model
construction and decode.
