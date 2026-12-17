# Max-TP versus Auto-Shard

Ratio > 1 means max-TP is slower. Median timed-phase proxy = batch × TTFT + (decode steps − 1) × TPOT. Compilation and the first decode iteration are excluded. Fewer than 3 successful samples is incomplete.

| Model | Case | Max-TP ok/resolved | Auto ok/resolved | Max-TP / Auto time | Max-TP meshes | Auto meshes |
|---|---|---:|---:|---:|---|---|
| llama1b | short | 3/3 | 3/3 | 1.120 | 2x2 | 1x1 |
| llama1b | short_long_output | 3/3 | 3/3 | 1.100 | 2x2 | 1x1 |
| llama1b | medium | 3/3 | 3/3 | 1.116 | 2x2 | 1x1 |
| llama1b | long | 3/3 | 3/3 | 1.122 | 2x2 | 1x4 |
| llama1b | very_long | 3/3 | 3/3 | 1.205 | 2x2 | 1x4 |
| llama1b | long_short_output | 3/3 | 3/3 | 1.402 | 2x2 | 1x4 |
| llama1b | batch4 | 3/3 | 3/3 | 1.098 | 2x2 | 1x4 |
