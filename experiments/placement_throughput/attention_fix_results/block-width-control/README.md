# Paired attention output block-width control

This study compares `attention_output_block_w=1` against `2` with identical
checkpoints, prompts, seeds, precision, grids, gates, and recorded token
trajectories.  The TinyLlama, Qwen2.5-7B, and Mistral trajectory files are
byte-identical between the paired studies.  Existing Qwen2.5-1.5B block-1 and
block-2 studies provide the fourth control.

| Model | Grid | Block 1 | Block 2 |
|---|---:|---|---|
| Qwen2.5-1.5B | 2/4/8 | numerical rejection at cache layer 5 | pass |
| TinyLlama-1.1B | 2/4/8 | numerical rejection at cache layer 7 | pass |
| Qwen2.5-7B | 2 | L1 capacity rejection | L1 capacity rejection |
| Qwen2.5-7B | 4/8 | numerical rejection at hidden layer 4 | pass |
| Mistral-7B | 2 | L1 capacity rejection | L1 capacity rejection |
| Mistral-7B | 4/8 | numerical rejection at cache layer 9 | pass |

Block-1 first failures were:

| Model | PCC | NRMSE | Gate crossed |
|---|---:|---:|---|
| Qwen2.5-1.5B | 0.99844164 | 0.05580513 | PCC and NRMSE |
| TinyLlama-1.1B | 0.99855924 | 0.05383386 | PCC and NRMSE |
| Qwen2.5-7B | 0.99860716 | 0.05290372 | PCC and NRMSE |
| Mistral-7B | 0.99897087 | 0.04586550 | PCC |

Every capacity-admitted block-1 shard failed the frozen numerical gate.  Every
matching block-2 shard passed numerical admission, exact eager/trace comparison,
and generation smoke.  The paired results establish that the block-width change,
rather than a different token path or model-specific accident, removes the
observed accumulated error on these four model shapes.

This is still an empirical kernel-program rule rather than a universal default.
The planner must validate divisibility and L1 capacity, and automatic selection
must consider performance: most passing shard programs remain slower than DRAM.
No cost model, gate, calibration, or automatic registry entry was changed.
