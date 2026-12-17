# Memory-first versus Auto-Shard

Three repetitions per selector/case. Ratio > 1 means memory-first is slower. Timed-phase proxy = batch × TTFT + (decode steps − 1) × TPOT; excludes compilation and the first decode step.

| Model | Case | Heuristic ok/attempted | Auto-Shard ok/attempted | Heuristic / Auto time | Heuristic chips | Auto chips |
|---|---|---:|---:|---:|---|---|
| llama | short | 3/3 | 3/3 | 1.259 | [1] | [4] |
| llama | short_long_output | 3/3 | 3/3 | 1.260 | [1] | [4] |
| llama | medium | 3/3 | 3/3 | 1.355 | [1] | [4] |
| llama | long | 3/3 | 3/3 | 1.680 | [1] | [4] |
| llama | very_long | 3/3 | 3/3 | 2.078 | [1] | [4] |
| llama | long_short_output | 3/3 | 3/3 | 2.815 | [1] | [4] |
| llama | batch4 | 3/3 | 3/3 | 1.648 | [1] | [4] |
| qwen | short | 3/3 | 3/3 | 1.486 | [1] | [4] |
| qwen | short_long_output | 3/3 | 3/3 | 1.475 | [1] | [4] |
| qwen | medium | 3/3 | 3/3 | 1.578 | [1] | [4] |
| qwen | long | 3/3 | 3/3 | 1.889 | [1] | [4] |
| qwen | very_long | 3/3 | 3/3 | 2.222 | [1] | [4] |
| qwen | long_short_output | 3/3 | 3/3 | 2.929 | [1] | [4] |
| qwen | batch4 | 3/3 | 3/3 | 1.808 | [1] | [4] |
| phi | short | 3/3 | 3/3 | 1.188 | [1] | [4] |
| phi | short_long_output | 3/3 | 3/3 | 1.200 | [1] | [4] |
| phi | medium | 3/3 | 3/3 | 1.269 | [1] | [4] |
| phi | long | 3/3 | 3/3 | 1.609 | [1] | [4] |
| phi | very_long | 3/3 | 3/3 | 1.994 | [1] | [4] |
| phi | long_short_output | 3/3 | 3/3 | 2.383 | [1] | [4] |
| phi | batch4 | 3/3 | 3/3 | 1.761 | [1] | [4] |
