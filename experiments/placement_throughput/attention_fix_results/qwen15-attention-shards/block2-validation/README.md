# Attention output block validation

The width-sharded attention output projection first diverged from the DRAM
reference inside the Wo matmul.  The collective and memory-layout conversions
did not add error.  A hardware sweep therefore varied the matmul K-accumulation
block while preserving the checkpoint, prompt, recorded token trajectory,
precision, grid, and numerical gates.

`in0_block_w=2` was the only tested setting that made the complete first
attention block bit-exact.  Blocks 1, 3, 4, 6, 8, and 12 retained small
differences.  Block 24 was rejected because its 1,554,272-byte circular-buffer
request exceeded the 1,499,136-byte L1 limit.  See `block-sweep.json`.

The selected block was then used for fresh full-decoder admission on
Qwen2.5-1.5B: 28 layers, the recorded 128-token trajectory, eager and trace
execution, three matched 127-step timing repetitions, and generation smoke.
All 2-, 4-, and 8-core output-sharded plans passed PCC >= 0.999, NRMSE <= 0.05,
exact eager/trace comparison, and smoke.  No plans were rejected.

| Plan | Median TPOT (ms) | Tokens/s |
|---|---:|---:|
| DRAM reference | 17.4939 | 57.1628 |
| Wo width-sharded, 2 cores | 19.6848 | 50.8006 |
| Wo width-sharded, 4 cores | 18.0329 | 55.4541 |
| Wo width-sharded, 8 cores | 17.2073 | 58.1150 |

The best next step is to keep block 2 on the admitted manual attention-shard
plans and validate it on the other downloaded model families before adding an
automatic cost-model candidate.  Higher output precision and kernel changes
remain fallback options if another shape does not reproduce this result.  Gate
relaxation is unnecessary and was not used.
