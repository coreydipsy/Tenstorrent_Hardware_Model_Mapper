# Automatic selection predictions

All candidates are costed at micro batch = global batch / DP. Lower predicted completion time wins.
Workload proxy: 824 prefill tokens and 200 decode steps, matching the demo sizing for max_seq_len=1024.
Measured prompts come from the same input file as the prior sweep; their actual token lengths can differ from this proxy.

| Model | Global batch | Picked mesh | DP | Micro batch |
|---|---:|---|---:|---:|
| llama | 1 | (1, 4) | 1 | 1 |
| llama | 2 | (1, 4) | 1 | 2 |
| llama | 4 | (1, 4) | 1 | 4 |
| llama | 8 | (1, 4) | 1 | 8 |
| llama | 16 | (1, 4) | 1 | 16 |
| llama | 32 | (1, 4) | 1 | 32 |
| llama | 64 | (1, 2) | 2 | 32 |
| llama | 128 | (1, 1) | 4 | 32 |
| qwen | 1 | (1, 4) | 1 | 1 |
| qwen | 2 | (1, 4) | 1 | 2 |
| qwen | 4 | (1, 4) | 1 | 4 |
| qwen | 8 | (1, 4) | 1 | 8 |
| qwen | 16 | (1, 4) | 1 | 16 |
| qwen | 32 | (1, 4) | 1 | 32 |
| qwen | 64 | (1, 2) | 2 | 32 |
| qwen | 128 | (1, 1) | 4 | 32 |
| phi | 1 | (1, 4) | 1 | 1 |
| phi | 2 | (1, 4) | 1 | 2 |
| phi | 4 | (1, 4) | 1 | 4 |
| phi | 8 | (1, 4) | 1 | 8 |
| phi | 16 | (1, 4) | 1 | 16 |
| phi | 32 | (1, 4) | 1 | 32 |
| phi | 64 | (1, 2) | 2 | 32 |
| phi | 128 | (1, 1) | 4 | 32 |

## Comparison with completed fixed-global-batch experiments

Agreement is checked against the three measured four-chip plans, not every candidate the optimizer considers.
Predicted time includes prefill; the previous measured metric is decode throughput, so agreement is a ranking check only.

| Model | Global batch | Predicted pick | Measured winner | Median decode tok/s | Match |
|---|---:|---|---|---:|---|
| llama | 4 | (1, 4), DP1 | TP4/DP1 | 132.00 | yes |
| llama | 8 | (1, 4), DP1 | TP4/DP1 | 259.51 | yes |
| qwen | 4 | (1, 4), DP1 | TP4/DP1 | 151.82 | yes |
| qwen | 8 | (1, 4), DP1 | TP4/DP1 | 296.70 | yes |
| phi | 4 | (1, 4), DP1 | TP4/DP1 | 188.20 | yes |
| phi | 8 | (1, 4), DP1 | TP4/DP1 | 370.91 | yes |
