# Mistral-7B 2x2 joint placement smoke (2026-12-06)

The profile-free joint selector was exercised on the four-chip `N150x4`
2x2 mesh with `/home/corey/models/Mistral-7B-Instruct-v0.3`, batch 1, DP 1,
trace mode, host sampling, `max_seq_len=4096`, and a 128-token decode
workload. No latency profile or converted weights were added to the archive.

The automatically selected complete plan was:

```text
mesh:       2x2
attention:  intermediate_axis=1, model_axis=None
MLP:        intermediate_axis=1, model_axis=None
local:      r_l1__a_dram__m_l1
profile:    none (analytical/profile-free)
predicted:  3787.593 ms
```

The hardware demo passed, and the observer confirmed the selected plan on all
32 decoder layers:

| Check | Observed |
|---|---:|
| Attention layers | 32/32 |
| MLP layers | 32/32 |
| QKV layers | 32/32 |
| Attention activation | DRAM |
| MLP activation | L1 |
| Residual activation | L1 |
| Eager/trace demo | pass |

This establishes that the shared runtime scope and shape-driven joint ranking
path work for a second decoder family, not only Qwen3.
