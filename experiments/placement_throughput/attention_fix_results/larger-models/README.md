# Larger-model attention placement validation

Two public checkpoints larger than the previous 7B controls were downloaded
and verified against their Hugging Face weight indexes.  Converted weights and
checkpoint files are excluded from this repository.

## Qwen3-8B

Qwen3-8B has 36 layers and hidden width 4096.  Its block-1 and block-2 studies
used byte-identical recorded token trajectories.

| Grid | Block 1 | Block 2 |
|---:|---|---|
| 2 cores | L1 envelope rejection (497,664 B/core > 262,144 B) | same rejection |
| 4 cores | numerical rejection at hidden layer 7 | pass |
| 8 cores | numerical rejection at hidden layer 7 | pass |

The block-1 failure was PCC 0.99897939 and NRMSE 0.04519816.  Both block-2
plans passed the frozen PCC/NRMSE gate, exact eager/trace comparison, and
generation smoke.

| Plan | Median TPOT (ms) | Tokens/s |
|---|---:|---:|
| DRAM | 45.4177 | 22.0178 |
| block-2, 4 cores | 57.0504 | 17.5284 |
| block-2, 8 cores | 49.8160 | 20.0739 |

The accurate shard programs are slower than DRAM and remain excluded from
automatic selection.

## Qwen2.5-14B

Qwen2.5-14B has 48 layers and hidden width 5120.  The runtime probe passed and
the complete checkpoint began loading on the N150.  The DRAM baseline then
exhausted device memory before trajectory generation: every DRAM bank had
2,867,072 bytes free, while the next allocation required 3,249,856 bytes per
bank.  Candidate execution did not start.

This is a physical single-device capacity boundary rather than a numerical or
sharding failure.  Testing this model requires a multi-device mesh or a model
loading/weight-placement change.  Repeating another dense 14B checkpoint on the
same one-device path would reproduce the same limitation, so the second useful
larger control was Qwen3-8B.

No cost model, numerical gate, calibration, or automatic registry entry was
changed.
