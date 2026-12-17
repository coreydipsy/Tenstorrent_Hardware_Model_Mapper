# Model-weighted workload heuristic versus historical AUTO

All new rows are fresh. Prior observations remain separate and temporally separated. Ratios require three successful repetitions on both sides; ratio > 1 means slower. Timed-phase proxy = batch × TTFT + (D − 1) × TPOT, excluding compilation and first decode.

| Model | Sampling | Case | New ok/resolved | New mesh | AUTO mesh | Heuristic/AUTO timed-phase |
|---|---|---|---:|---|---|---:|
| llama | host | short | 3/3 | 1x1 | 1x4 | 1.256 |
| llama | host | short_long_output | 3/3 | 1x1 | 1x4 | 1.259 |
| llama | host | medium | 3/3 | 1x2 | 1x4 | 1.085 |
| llama | host | long | 3/3 | 1x4 | 1x4 | 0.998 |
| llama | host | very_long | 3/3 | 1x4 | 1x4 | 0.993 |
| llama | host | long_short_output | 3/3 | 1x4 | 1x4 | 0.999 |
| llama | host | batch4 | 3/3 | 1x4 | 1x4 | 1.029 |
| qwen | host | short | 3/3 | 1x1 | 1x4 | 1.487 |
| qwen | host | short_long_output | 3/3 | 1x1 | 1x4 | 1.481 |
| qwen | host | medium | 3/3 | 1x2 | 1x4 | 1.196 |
| qwen | host | long | 3/3 | 1x4 | 1x4 | 1.004 |
| qwen | host | very_long | 3/3 | 1x4 | 1x4 | 1.006 |
| qwen | host | long_short_output | 3/3 | 1x4 | 1x4 | 0.999 |
| qwen | host | batch4 | 3/3 | 1x4 | 1x4 | 1.005 |
| phi | host | short | 3/3 | 1x1 | 1x4 | 1.189 |
| phi | host | short_long_output | 3/3 | 1x1 | 1x4 | 1.197 |
| phi | host | medium | 3/3 | 1x1 | 1x4 | 1.269 |
| phi | host | long | 3/3 | 1x4 | 1x4 | 1.002 |
| phi | host | very_long | 3/3 | 1x4 | 1x4 | 1.000 |
| phi | host | long_short_output | 3/3 | 1x4 | 1x4 | 1.001 |
| phi | host | batch4 | 3/3 | 1x4 | 1x4 | 0.998 |
| llama1b | host | short | 3/3 | 1x1 | 1x1 | 1.002 |
| llama1b | host | short_long_output | 3/3 | 1x1 | 1x1 | 1.019 |
| llama1b | host | medium | 3/3 | 1x1 | 1x1 | 0.982 |
| llama1b | host | long | 3/3 | 1x2 | 1x4 | 1.052 |
| llama1b | host | very_long | 3/3 | 1x4 | 1x4 | 0.997 |
| llama1b | host | long_short_output | 3/3 | 1x4 | 1x4 | 1.002 |
| llama1b | host | batch4 | 3/3 | 1x2 | 1x4 | 1.029 |
| qwen | default | short | 3/3 | 1x1 | 1x2 | 1.285 |
| qwen | default | short_long_output | 3/3 | 1x1 | 1x2 | 1.284 |
| qwen | default | medium | 3/3 | 1x2 | 1x2 | 1.008 |
| qwen | default | long | 3/3 | 1x4 | 1x2 | 1.085 |
| qwen | default | very_long | 3/3 | 1x4 | 1x4 | 1.001 |
| qwen | default | long_short_output | 3/3 | 1x4 | 1x4 | 0.998 |
| qwen | default | batch4 | 3/3 | 1x4 | 1x2 | 1.109 |
