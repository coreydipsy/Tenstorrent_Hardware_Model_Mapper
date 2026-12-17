# Max-TP 1x4 rerun versus previous max-TP

All new rows are fresh. Prior observations remain separate and temporally separated. Ratios require three successful repetitions on both sides; ratio > 1 means slower. Timed-phase proxy = batch × TTFT + (D − 1) × TPOT, excluding compilation and first decode.

| Model | Sampling | Case | New ok/resolved | New mesh | Old mesh | New/old timed-phase |
|---|---|---|---:|---|---|---:|
| llama | host | short | 3/3 | 1x4 | 2x2 | 0.923 |
| llama | host | short_long_output | 3/3 | 1x4 | 2x2 | 0.914 |
| llama | host | medium | 3/3 | 1x4 | 2x2 | 0.884 |
| llama | host | long | 3/3 | 1x4 | 2x2 | 0.830 |
| llama | host | very_long | 3/3 | 1x4 | 2x2 | 0.746 |
| llama | host | long_short_output | 3/3 | 1x4 | 2x2 | 0.646 |
| llama | host | batch4 | 3/3 | 1x4 | 2x2 | 0.832 |
| qwen | host | short | 3/3 | 1x4 | 2x2 | 0.855 |
| qwen | host | short_long_output | 3/3 | 1x4 | 2x2 | 0.868 |
| qwen | host | medium | 3/3 | 1x4 | 2x2 | 0.823 |
| qwen | host | long | 3/3 | 1x4 | 2x2 | 0.740 |
| qwen | host | very_long | 3/3 | 1x4 | 2x2 | 0.663 |
| qwen | host | long_short_output | 3/3 | 1x4 | 2x2 | 0.545 |
| qwen | host | batch4 | 3/3 | 1x4 | 2x2 | 0.747 |
| phi | host | short | 3/3 | 1x4 | 2x2 | 0.922 |
| phi | host | short_long_output | 3/3 | 1x4 | 2x2 | 0.917 |
| phi | host | medium | 3/3 | 1x4 | 2x2 | 0.881 |
| phi | host | long | 3/3 | 1x4 | 2x2 | 0.773 |
| phi | host | very_long | 3/3 | 1x4 | 2x2 | 0.691 |
| phi | host | long_short_output | 3/3 | 1x4 | 2x2 | 0.633 |
| phi | host | batch4 | 3/3 | 1x4 | 2x2 | 0.810 |
| llama1b | host | short | 3/3 | 1x4 | 2x2 | 1.032 |
| llama1b | host | short_long_output | 3/3 | 1x4 | 2x2 | 0.977 |
| llama1b | host | medium | 3/3 | 1x4 | 2x2 | 0.940 |
| llama1b | host | long | 3/3 | 1x4 | 2x2 | 0.903 |
| llama1b | host | very_long | 3/3 | 1x4 | 2x2 | 0.851 |
| llama1b | host | long_short_output | 3/3 | 1x4 | 2x2 | 0.714 |
| llama1b | host | batch4 | 3/3 | 1x4 | 2x2 | 0.910 |
| qwen | default | short | 3/3 | 1x4 | 2x2 | 1.339 |
| qwen | default | short_long_output | 3/3 | 1x4 | 2x2 | 1.338 |
| qwen | default | medium | 3/3 | 1x4 | 2x2 | 1.260 |
| qwen | default | long | 3/3 | 1x4 | 2x2 | 1.052 |
| qwen | default | very_long | 3/3 | 1x4 | 2x2 | 0.890 |
| qwen | default | long_short_output | 3/3 | 1x4 | 2x2 | 0.637 |
| qwen | default | batch4 | 3/3 | 1x4 | 2x2 | 1.072 |
