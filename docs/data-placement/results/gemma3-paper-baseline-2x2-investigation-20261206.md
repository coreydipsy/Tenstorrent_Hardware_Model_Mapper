# Gemma 3 27B 2x2 paper-baseline investigation (2026-12-06)

## What the previous OOM actually used

The earlier `cap-matrix-gemma3-27b-2x2-20261205` baseline was not the paper
configuration. Its runtime log records:

```text
attention: intermediate_axis=1, model_axis=None
MLP:       intermediate_axis=1, model_axis=None
max_seq_len: 4096
batch: 1, trace: true, KV_CACHE: BFLOAT16
```

The paper configuration is attention `(intermediate_axis=0, model_axis=1)`
and MLP `(intermediate_axis=1, model_axis=0)`, with batch 1, maximum sequence
length 1024, and 200 generation steps under tracing. Thus the old OOM cannot
be used to declare Gemma 2x2 inherently infeasible.

Using the current Gemma precision policy (BF16 QKV/Wo, BF4 FF1/FF3, BF8 FF2),
the shape-level estimate is approximately:

| Configuration | Per-device weights | KV cache at max sequence |
|---|---:|---:|
| Previous pair (2-way attention + 2-way MLP) | 11.12 GiB | 0.97 GiB head-sharded |
| Paper pair (2D attention + 2D MLP) | 5.56 GiB | 0.24 GiB head-sharded at 1024 |

The 4096-token KV allocation is four times larger than the paper’s 1024-token
allocation. The old run then failed while allocating a 61,415,424-byte DRAM
buffer with only 485,376 bytes free, consistent with the less-sharded weights
and oversized KV reservation exhausting a device bank.

## Matched reproduction status

The joint benchmark harness now accepts arbitrary generation lengths (including
200) while preserving the timed boundary that excludes decode iteration zero.
Its host-only planner confirms the exact paper pair is legal and pins the DRAM
baseline correctly.

Five hardware attempts were made with the paper pair, batch 1, tracing,
`max_seq_len=1024`, and 200 generated steps. None reached model allocation:
four attempts failed during topology discovery on Ethernet core e1-6 with
post code `2040000`; the fifth saw the same e1-6 failure after using the
runtime SFPI compiler path. An independent health probe immediately afterward
also failed on e1-6. These are infrastructure blocks, not OOM results.

The attempt logs and health probe are retained in
`experiments/placement_throughput/generated/gemma3-paper-baseline-2x2-20261206/`.
The baseline must be rerun after fabric health is restored before testing any
new L1 placement. No numerical threshold or placement eligibility was changed.
