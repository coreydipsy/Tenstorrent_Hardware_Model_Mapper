# Independent activation-role hardware validation

All **24 configurations passed**, totaling **352 eager decode steps and 352
changing-input trace replays**. Every mixed policy matched its corresponding
all-DRAM baseline exactly. All trace outputs matched eager outputs exactly.

## Matrix and checks

| Cases | Backends | Steps per case | Eager / trace total |
|---|---|---:|---:|
| All eight residual/attention/MLP DRAM/L1 combinations | Reference and optimized | 4 | 64 / 64 |
| All-DRAM plus residual-only, attention-only and MLP-only L1 | Reference and optimized | 36 | 288 / 288 |

Long cases cross the KV-cache page boundary at position 32. Each backend and
step count has its own all-DRAM baseline. There were no failed hardware attempts,
allocation fallbacks or resets in this matrix.

This uses the same single-chip, synthetic Llama-3.2-1B-shaped production decoder,
normal Meta/fused-QK rotary and performance-precision configuration documented in
[the preceding report](DEFAULT_PROFILE_RESULTS.md). Weights are deterministic
synthetic tensors; no checkpoint, tokenizer or downloaded model is required.
The existing memory-first selector is used for the unique single-chip placement.
The cost model is unchanged.

The harness asserts actual attention/MLP input and output memory, norm output
memory, selectable linear/product output memory and residual operands/output
memory during eager execution. It recorded 4,048 operation observations. The
trace checks reuse the same production path with persistent inputs and positions
updated between replays; eager and trace caches are independently reset after
warmup/capture. Independent CPU math and KV-history checks are retained.

| Metric | Result |
|---|---:|
| Minimum output CPU PCC | 0.996143401 |
| Minimum KV CPU PCC | 0.999903440 |
| Required CPU PCC | 0.99 |
| Maximum difference from matched all-DRAM baseline | 0 |
| Eager / trace match | Exact on all 352 steps |

## Evidence and reproduction

[Machine-readable results](granular-results.json) retain every per-step metric,
policy, precision profile, baseline identity and counted memory observation.
Repeated identical observations are stored once with a count. Original full JSON,
logs and output tensors remain under the ignored `generated/` directory; their
paths and JSON hashes are recorded. The summary records production source hashes
for the uncommitted implementation on base `db301f58f9`, plus each run's exact
harness hash. Runtime and device setup match the preceding report.

With that configured runtime and an idle device, an example mixed case is:

```bash
python experiments/activation_residency/synthetic_decoder.py \
  --component decoder --implementation reference --profile default_performance \
  --memory dram --residual-memory dram --attention-memory dram --mlp-memory l1 \
  --steps 36 --output /tmp/mlp-l1-new-attempt.json
```

Use a fresh output path for each attempt. To compare outputs, first run all-DRAM
with the same backend/profile/steps, then pass its `.pt` file using `--baseline`.
The harness checks device idleness and takes the shared experiment lock.

The CPU suite separately passes 28 tests, including all eight policies across
replicated/fused/fractured paths and Gemma's optional norm branches. Hardware
coverage here is one-chip standard decoder execution. Gemma hardware, multi-chip
collectives, full-model generation, other shapes and general L1 capacity remain
outside this evidence. These checks establish correctness, not performance.

The exact historical harness is preserved in [this snapshot](snapshots/synthetic_decoder_granular.py); the active harness now also supports local-layout checks.
