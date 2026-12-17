# Teacher-forced NLL validation (Qwen2.5-1.5B)

The decoder was run on the four-chip `N300x1x4` mesh with host sampling forced for every placement. A fixed prompt and token sequence were used; each step scored the target token and then fed that same target into the next step. The 100-token continuation was evaluated without storing full-vocabulary histories.

| Configuration | Average NLL | Perplexity | Tokens | Result |
| --- | ---: | ---: | ---: | --- |
| DRAM attention (baseline) | 0.1484133927 | 1.1599923296 | 100 | passed |
| Original L1 attention | 0.1745292382 | 1.1906855554 | 100 | passed |
| Width-sharded L1 attention (`qkv_memory=dram`, `output_block_w=1`) | 0.1528067438 | 1.1650997944 | 100 | passed |

Relative to DRAM, original L1 adds 0.0261158455 NLL (17.60%) and 0.0306932257 perplexity; width-sharded L1 adds 0.0043933511 NLL (2.96%) and 0.0051074648 perplexity. These are quality measurements only; host sampling changes the execution path and is not a performance result. Existing numerical gates were not changed.

Hardware logs and JSON result files are retained in the ignored generated study directory `experiments/placement_throughput/generated/teacher-forced-qwen15-20261110/`.
