# Max-TP versus Auto-Shard

Ratio > 1 means max-TP is slower. Median timed-phase proxy = batch × TTFT + (decode steps − 1) × TPOT. Compilation and the first decode iteration are excluded. Fewer than 3 successful samples is incomplete.

| Model | Case | Max-TP ok/resolved | Auto ok/resolved | Max-TP / Auto time | Max-TP meshes | Auto meshes |
|---|---|---:|---:|---:|---|---|
| llama | short | 3/3 | 3/3 | 1.093 | 2x2 | 1x4 |
| llama | short_long_output | 3/3 | 3/3 | 1.096 | 2x2 | 1x4 |
| llama | medium | 3/3 | 3/3 | 1.132 | 2x2 | 1x4 |
| llama | long | 3/3 | 3/3 | 1.208 | 2x2 | 1x4 |
| llama | very_long | 3/3 | 3/3 | 1.331 | 2x2 | 1x4 |
| llama | long_short_output | 3/3 | 3/3 | 1.551 | 2x2 | 1x4 |
| llama | batch4 | 3/3 | 3/3 | 1.209 | 2x2 | 1x4 |
| qwen | short | 3/3 | 3/3 | 1.182 | 2x2 | 1x4 |
| qwen | short_long_output | 3/3 | 3/3 | 1.162 | 2x2 | 1x4 |
| qwen | medium | 3/3 | 3/3 | 1.225 | 2x2 | 1x4 |
| qwen | long | 3/3 | 3/3 | 1.354 | 2x2 | 1x4 |
| qwen | very_long | 3/3 | 3/3 | 1.506 | 2x2 | 1x4 |
| qwen | long_short_output | 3/3 | 3/3 | 1.831 | 2x2 | 1x4 |
| qwen | batch4 | 3/3 | 3/3 | 1.343 | 2x2 | 1x4 |
| phi | short | 3/3 | 3/3 | 1.082 | 2x2 | 1x4 |
| phi | short_long_output | 3/3 | 3/3 | 1.098 | 2x2 | 1x4 |
| phi | medium | 3/3 | 3/3 | 1.135 | 2x2 | 1x4 |
| phi | long | 3/3 | 3/3 | 1.294 | 2x2 | 1x4 |
| phi | very_long | 3/3 | 3/3 | 1.444 | 2x2 | 1x4 |
| phi | long_short_output | 3/3 | 3/3 | 1.584 | 2x2 | 1x4 |
| phi | batch4 | 3/3 | 3/3 | 1.240 | 2x2 | 1x4 |
