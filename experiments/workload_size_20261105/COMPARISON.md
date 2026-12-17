# Workload-size heuristic versus historical AUTO

All new rows are fresh. Prior observations remain separate and temporally separated. Ratios require three successful repetitions on both sides; ratio > 1 means slower. Timed-phase proxy = batch × TTFT + (D − 1) × TPOT, excluding compilation and first decode.

| Model | Sampling | Case | New ok/resolved | New mesh | AUTO mesh | Heuristic/AUTO timed-phase |
|---|---|---|---:|---|---|---:|
| llama | host | short | 3/3 | 1x1 | 1x4 | 1.254 |
| llama | host | short_long_output | 3/3 | 1x1 | 1x4 | 1.257 |
| llama | host | medium | 3/3 | 1x2 | 1x4 | 1.083 |
| llama | host | long | 3/3 | 1x4 | 1x4 | 0.996 |
| llama | host | very_long | 3/3 | 1x4 | 1x4 | 0.992 |
| llama | host | long_short_output | 3/3 | 1x4 | 1x4 | 0.999 |
| llama | host | batch4 | 3/3 | 1x4 | 1x4 | 1.009 |
| qwen | host | short | 3/3 | 1x1 | 1x4 | 1.479 |
| qwen | host | short_long_output | 3/3 | 1x1 | 1x4 | 1.472 |
| qwen | host | medium | 3/3 | 1x2 | 1x4 | 1.196 |
| qwen | host | long | 3/3 | 1x4 | 1x4 | 1.001 |
| qwen | host | very_long | 3/3 | 1x4 | 1x4 | 0.998 |
| qwen | host | long_short_output | 3/3 | 1x4 | 1x4 | 1.000 |
| qwen | host | batch4 | 3/3 | 1x4 | 1x4 | 1.004 |
| phi | host | short | 3/3 | 1x1 | 1x4 | 1.188 |
| phi | host | short_long_output | 3/3 | 1x1 | 1x4 | 1.198 |
| phi | host | medium | 3/3 | 1x2 | 1x4 | 1.115 |
| phi | host | long | 3/3 | 1x4 | 1x4 | 1.000 |
| phi | host | very_long | 3/3 | 1x4 | 1x4 | 0.999 |
| phi | host | long_short_output | 3/3 | 1x4 | 1x4 | 1.001 |
| phi | host | batch4 | 3/3 | 1x4 | 1x4 | 0.998 |
| llama1b | host | short | 3/3 | 1x1 | 1x1 | 0.997 |
| llama1b | host | short_long_output | 3/3 | 1x1 | 1x1 | 0.998 |
| llama1b | host | medium | 3/3 | 1x2 | 1x1 | 1.069 |
| llama1b | host | long | 3/3 | 1x4 | 1x4 | 1.004 |
| llama1b | host | very_long | 3/3 | 1x4 | 1x4 | 0.996 |
| llama1b | host | long_short_output | 3/3 | 1x4 | 1x4 | 1.002 |
| llama1b | host | batch4 | 3/3 | 1x4 | 1x4 | 0.990 |
| qwen | default | short | 3/3 | 1x1 | 1x2 | 1.292 |
| qwen | default | short_long_output | 3/3 | 1x1 | 1x2 | 1.278 |
| qwen | default | medium | 3/3 | 1x2 | 1x2 | 1.006 |
| qwen | default | long | 3/3 | 1x4 | 1x2 | 1.085 |
| qwen | default | very_long | 3/3 | 1x4 | 1x4 | 1.000 |
| qwen | default | long_short_output | 3/3 | 1x4 | 1x4 | 0.998 |
| qwen | default | batch4 | 3/3 | 1x4 | 1x2 | 1.109 |
