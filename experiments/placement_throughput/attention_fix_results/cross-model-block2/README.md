# Cross-model attention output block validation

This study tests `attention_output_block_w=2` without changing the numerical
gates or admitting the configuration into automatic selection.  Each model uses
a fresh recorded 128-token trajectory, full decoder execution, eager and trace
admission, three matched 127-step timing repetitions, and generation smoke on
one Wormhole device.

| Model | Hidden width | Admitted grids | Rejected grids |
|---|---:|---|---|
| Qwen2.5-1.5B | 1536 | 2, 4, 8 | none |
| TinyLlama-1.1B | 2048 | 2, 4, 8 | none |
| Qwen2.5-7B | 3584 | 4, 8 | 2: 386,048 B/core exceeds 262,144 B budget |
| Mistral-7B | 4096 | 4, 8 | 2: 497,664 B/core exceeds 262,144 B budget |

Every admitted block-2 configuration passed PCC >= 0.999, NRMSE <= 0.05,
exact eager/trace comparison, and smoke.  The two rejections happened during
the L1 tensor-envelope check before candidate execution; they are not numerical
failures.

| Model | DRAM tok/s | w2 tok/s | w4 tok/s | w8 tok/s |
|---|---:|---:|---:|---:|
| TinyLlama-1.1B | 82.04 | 62.51 | 73.54 | 79.47 |
| Qwen2.5-7B | 26.38 | rejected | 22.33 | 24.59 |
| Mistral-7B | 25.61 | rejected | 20.17 | 23.20 |

The first TinyLlama attempt exposed a harness assumption: it requested a 4096
token context from a checkpoint whose maximum is 2048.  The harness now records
and uses `min(4096, max_position_embeddings)` from each checkpoint.  All studies
were restarted in fresh directories after that source change.

The result supports block width 2 as a numerically valid program choice for the
tested shapes, but not as a universal automatic choice.  Grid capacity must be
checked first, and all tested sharded variants except Qwen2.5-1.5B w8 were slower
than DRAM.  Automatic selection should therefore remain disabled until the
cost model represents the grid, local contraction geometry, capacity, and
measured transfer/program overhead.
