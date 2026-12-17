# Qwen2.5-7B 1x1 teacher-forced quality check (2026-12-07)

All implementations used the same fixed prompt and 100 target token IDs with
host sampling. The quality check is separate from timing and does not treat
DRAM as numerical ground truth.

| Implementation | Average NLL | Perplexity |
|---|---:|---:|
| Hugging Face FP32 reference | 1.23010789 | 3.42159866 |
| DRAM interleaved | 0.30073397 | 1.35084993 |
| L1 interleaved | 0.32015872 | 1.37734636 |
| L1 shape-driven width-sharded | 0.30777702 | 1.36039762 |

Relative to DRAM, L1 interleaved is +6.46% NLL and +1.96% perplexity;
shape-driven width-sharded L1 is +2.34% NLL and +0.71% perplexity. All three
TTNN decoder runs passed. These values are quality observations for this
held-out sequence, not admission-threshold changes.

Inputs are the fixed prompt and target files under
`experiments/placement_throughput/generated/teacher-forced-qwen15-20261110/`.
