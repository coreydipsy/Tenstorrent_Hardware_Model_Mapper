# Gemma 3 27B 1x4 joint placement smoke (2026-12-06)

This run exercised the profile-free joint selector and Gemma-specific decoder
dispatch on the four-chip `1x4` mesh using
`/home/corey/models/gemma-3-27b-it`, batch 1, DP 1, trace mode, host sampling,
`max_seq_len=4096`, and a 128-token decode workload. The checkpoint reports
the canonical runtime model name `gemma-3-27b`; the selector now accepts that
name and the display-name spelling used by existing profiles.

## Result

The complete joint selector chose the analytical DRAM fallback:

```text
mesh:       1x4
attention:  intermediate_axis=1, model_axis=None
MLP:        intermediate_axis=1, model_axis=None
local:      DRAM analytical
profile:    none
predicted:  8464.589 ms
```

The demo passed and the observer saw the selected plan consistently on all 62
decoder layers:

| Check | Observed |
|---|---:|
| Attention layers | 62/62 |
| MLP layers | 62/62 |
| QKV layers | 62/62 |
| Gemma decoder dispatch | pass |
| Eager/trace demo | pass |

This is not a local-placement execution failure. The shape-driven local
candidates remain profile-free and structurally available, but the analytical
model selected the DRAM baseline for this large Gemma workload. The existing
Gemma 1x4 capability study separately records successful L1 residency
execution. The joint smoke therefore validates model-name handling, complete
plan propagation, and safe DRAM fallback without claiming that the current
first-order local estimate is a good Gemma latency predictor.

