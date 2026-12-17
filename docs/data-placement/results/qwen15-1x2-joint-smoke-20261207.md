# Qwen2.5-1.5B 1x2 joint smoke

## Matched hardware runs

Both runs used the same Qwen2.5-1.5B checkpoint, batch 1, traced decode,
maximum sequence length 1024, host sampling, and a 16-token smoke workload on
the 1x2 submesh of the four-chip N300 system.

| run | selection/execution | result | first-token rate |
| --- | --- | --- | ---: |
| `qwen15-1x2-joint-auto-20261207-v5` | unrestricted joint AUTO; selected `(1,2)`, DP=1, DRAM analytical local fallback | pass | 60.21 tok/s |
| `qwen15-1x2-all-l1-interleaved-20261207-v1` | explicit residual/attention/MLP L1-interleaved placement | pass | 59.42 tok/s |

The joint run opened the four-chip mesh, selected and froze the complete
cross-chip plan before model construction, captured the decode trace, and
completed the test with `rc=0`. The explicit L1 run logged
`auto-shard: decode activation residency=l1` and also completed with `rc=0`.
The logs are preserved under the corresponding directories in
`experiments/placement_throughput/results/`.

These are capability smokes, not ranking measurements: one short repetition
per plan is insufficient for selection regret or a performance claim. The
joint selector choosing DRAM is a valid outcome and confirms that local
placement is considered without forcing L1.
