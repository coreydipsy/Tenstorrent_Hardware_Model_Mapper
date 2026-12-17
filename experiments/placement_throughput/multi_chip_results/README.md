# Four-chip data-placement validation

These results exercise the auto-shard decoder on all four Wormhole devices as a logical `1x4` mesh. The runtime is `/home/abhi/tt-metal`; the required topology is `n300_2x2_count2_mesh_graph_descriptor.textproto`. Converted weights and correctness tensors are excluded.

## Qwen2.5-1.5B complete decoder

The capability study ran 28 layers, a recorded 128-token prompt, 128 decode tokens, eager numerical checks at positions 128/191/255, exact trace checks for logits and every per-device KV-cache shard, three matched timing repetitions, and a generation smoke test.

| Admitted plan | Median TPOT | Throughput |
|---|---:|---:|
| DRAM baseline | 16.520 ms | 60.53 tok/s |
| attention L1, QKV staged in DRAM | 16.662 ms | 60.02 tok/s |
| attention width-sharded, 2 cores/device | 19.431 ms | 51.46 tok/s |
| attention width-sharded, 4 cores/device | 17.788 ms | 56.22 tok/s |

Rejected plans:

- Attention 8-core layout: widths do not divide the grid in whole tiles.
- MLP 4-core and composed layouts: local widths do not divide the grid in whole tiles for this model/mesh placement.
- Residual 4-core layout: layer-0 hidden output failed the numerical gate (`PCC=0.9822`, `NRMSE=0.1934`).

The original eight interleaved DRAM/L1 combinations were also admitted at prompt lengths 128 and 2048. Four passed: DRAM baseline, MLP L1, residual L1, and residual+MLP L1. Every combination with the default attention-L1 path failed at layer 0 with the same numerical error. Frozen trajectories exist for development lengths 128/512/1024/2048 and held-out lengths 256/768/1536.

The four-chip cost workflow was then completed from fresh sources after enabling profile-bound multi-chip selection. It collected three matched development repetitions at 128/512/1024/2048, fit and froze a provisional profile, and evaluated 256/768/1536 without refitting. The 1536-token automatic choice passed. The 256- and 768-token comparisons remained statistically inconclusive after two additional noise-resolution repetitions because policy differences were only hundredths of a millisecond. The profile was therefore retained as unpromoted evidence and production will reject it.

## Wider models

Qwen2.5-7B and Qwen2.5-14B both pass four-chip probe, recorded trajectory, and eager complete-decoder execution. Their DRAM baselines fail exact trace replay at the first checked logits:

| Model | PCC | NRMSE |
|---|---:|---:|
| Qwen2.5-7B | 0.19535 | 1.12793 |
| Qwen2.5-14B | 0.13845 | 1.68420 |

The compile/eager path is correct and layer-0 cache state is exact in the diagnostic. Removing trace-time hidden-state clones did not fix the logits. Candidate admission and cost fitting therefore stop at the baseline gate for these models.

## Validator and runtime fixes

- Added `N150x4`/`N300x1x4` study meshes, explicit device IDs, and the working four-chip topology descriptor.
- Restored and compared every physical-device KV/cache shard rather than device 0 only.
- Kept Python tensor inspection outside Metalium trace capture; multi-chip trace checks use external logits and all KV-cache shards, while eager checks retain every layer hidden state.
- Deferred the stock KV-head divisibility assumption so auto-shard can select replicated KV heads for small-GQA models.
- Allowed attention local core layouts on multi-chip meshes with the existing per-device grid/capacity checks.
- Converted unsupported MLP geometry into a safe candidate rejection.
- Disabled the L1-heavy FP32 RMSNorm accumulator by default above hidden width 4096, while preserving explicit overrides.

No multi-chip calibration was promoted. All hardware measurements completed successfully; the only failed gate was statistical decisiveness at two held-out workloads.
