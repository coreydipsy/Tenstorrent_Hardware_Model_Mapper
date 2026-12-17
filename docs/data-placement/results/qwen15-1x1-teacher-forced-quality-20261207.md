# Qwen2.5-1.5B 1x1 teacher-forced quality check (2026-12-07)

This is an independent quality check for a completed single-chip placement
cell. All implementations consumed the same fixed prompt and 100 target token
IDs with host sampling; no performance timing was used.

| Implementation | Average NLL | Perplexity |
|---|---:|---:|
| Hugging Face FP32 reference | 1.18843642 | 3.28194562 |
| DRAM interleaved | 0.19373579 | 1.21377555 |
| L1 interleaved | 0.19373579 | 1.21377555 |
| L1 shape-driven width-sharded | 0.19662025 | 1.21728169 |

The DRAM and L1-interleaved paths produced identical scalar NLL on this
sequence. Width-sharded L1 was 0.00288446 higher NLL (1.49% relative to the
DRAM NLL) and 0.29% higher perplexity. This is recorded as a
quality observation, not as evidence that DRAM is numerical ground truth. The
three TTNN runs passed their decoder tests; the FP32 reference was run from
the local Hugging Face checkpoint.

Reproduction inputs are the fixed prompt and target files under
`experiments/placement_throughput/generated/teacher-forced-qwen15-20261110/`.
