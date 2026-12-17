# Attention layout capability: next implementation plan

Implementation update: see the [attention capability checkpoint](attention-capability-checkpoint.md)
for the new opt-in projection path and additional downloaded model families.
This document preserves the original plan and diagnostic checkpoint; accelerator
acceptance of the new path is still pending.

## Goal and ordering

Expose supported core-sharded attention execution through the auto-shard policy,
using geometry and operator contracts rather than Qwen-specific rules. This is
capability work before another large timing/calibration sweep. The user requested
that the current hardware work reach a useful checkpoint, then move to attention
support and eventually additional model families.

The hardware checkpoint is documented in
[the results report](../../experiments/placement_throughput/BLOCK_PLACEMENT_HARDWARE_RESULTS.md).
Both interleaved studies passed; expanded Qwen7B has a frozen development fit and
one preliminary held-out context. Remaining expanded timing is deliberately parked,
not failed, completed, or promoted. Keep its original source version and coefficients.

## What exists and what is missing

- Residual width/height/block layouts and width-sharded MLP programs are selectable.
- Attention residency is selectable, but its policy has no attention layout/grid.
- QKV head creation, fused rotary, SDPA and head concatenation already use required
  local layouts. Attention is not currently devoid of core-sharded operations.
- The reference QKV and output projections use TTNN's automatically selected linear
  programs. The optimized backend adds fused matmul/collective execution.
- The new missing interface is an explicit supported attention layout/program
  choice, with checked conversions between projection and head-operation layouts.

Relevant implementation paths are `act_layout.py`, `attention_auto_shard.py`,
`attention_auto_shard_optimized.py`, `model_config.py`, `decoder_auto_shard.py`
and the existing local-layout helpers. Existing SDPA/rotary/head contracts remain
constraints; a single grid cannot simply be passed indiscriminately to every op.

## First: locate the existing numerical failure

The hardware study rejected attention-L1 interleaved plans on both Qwen models.
Do not conceal that failure by using DRAM under an L1 policy, loosening gates,
or writing a model-name exception.

Use a bounded, untimed diagnostic with matched real inputs and the original
recorded trajectory. Inspect, in order:

1. Residual entering attention normalization and normalized attention input.
2. QKV projection/bias output and post-collective output.
3. Explicit memory and dtype conversion before head creation.
4. Head creation, Q/K normalization, rotary and cache-update inputs.
5. SDPA output, concatenation and output projection.

Find the earliest value divergence with actual dtype/layout assertions. Compare
DRAM and L1 paths on the same inputs; preserve failed stage tensors and source
hashes. Separate an operator-contract/setup issue from ordinary low-precision
rounding before choosing a fix. Test a proposed fix on both available checkpoints
and on bias/no-bias synthetic geometries. Stop for baseline/device-health failures.

## First sharding increment

Add explicit width-sharded projection execution for decode attention, including
both QKV and the output projection, with mandatory staging into supported head
kernels. This is not a claim that all internal attention stages share one grid.

- Extend the immutable activation policy with attention layout/grid and explicit
  program settings only where necessary. Interleaved remains the default.
- Require L1 for sharded attention, validate positive physical grids and reject
  ambiguous/unsupported settings. Manual requests must not silently fall back.
- Add a pure shape planner using actual local padded input and weight shapes,
  contraction dimensions, Q/KV head metadata, output width, dtype tile sizes,
  program divisibility and an estimated live-tensor envelope.
- Reuse a helper only when its contract actually matches; avoid coupling attention
  geometry to MLP hidden-width assumptions or copying model-specific constants.
- Execute the projections on explicit shards using compatible existing TTNN
  matmul programs. A boundary-only conversion does not count as sharded compute.
- Stage QKV into the precise memory/dtype expected by head creation. Preserve
  supported head/rotary/SDPA layouts and return the established attention-role
  output contract for residual addition.
- Treat active mesh collectives as separate staging boundaries. Initially limit
  hardware acceptance to the measured single-chip decode path; reject broader
  unsupported combinations clearly until validated.
- Inspect reference and optimized paths separately. Do not make fused execution
  silently take an untested unfused path. State any initial backend limitation.

The precise grid/program API is finalized after checking the installed operator
contracts and the numerical diagnostic. It must not be chosen to match one
Qwen timing table. Head-stage/SDPA grid selection can follow as another supported
candidate increment; L1 KV-cache support is a separate kernel-contract change.

## Verification and protection against overfitting

Implementation feasibility is based on shape, dtype, device and kernel contracts,
not model names or fitted timing constants. Numerical eligibility and empirical
performance profiles remain separate from that implementation.

CPU checks should cover MHA/GQA geometry, different head widths and Q/KV counts,
bias and no bias, invalid grids/divisibility, capacity rejection, policy precedence,
output-contract preservation and dispatch to the requested compute path.

Hardware checks should use several predeclared synthetic geometries representing
different supported model families, followed by matched real inputs on both local
Qwen checkpoints. Include more than one grid, eager and exact trace replay, changing
positions across a KV page boundary, and residual/MLP composition. Keep the current
PCC/NRMSE gates. Synthetic shape coverage is not pretrained-model validation.

After the capability passes, validate an additional supported pretrained family
on a separate dataset/checkpoint. Reserve it as validation rather than changing
implementation rules or fitting coefficients to make its results pass. Unknown
models must not inherit Qwen calibration automatically. Real-model access and
backend compatibility must be checked before choosing that checkpoint.

Do not collect another exhaustive cost-model sweep during this increment. Add
new automatic candidates only after numerical admission and a separately declared,
frozen evaluation plan. Preserve current defaults and scoped fallback behavior.

## Concrete next work

1. Publish the parked hardware checkpoint and setup fixes with compact archives.
2. Write/run the bounded attention-stage diagnostic and retain its first divergence.
3. Review the planner/execution design against actual TTNN contracts and CPU cases.
4. Implement the first supported projection-sharded path, then run the bounded
   numerical/trace matrix. Report supported and rejected geometries explicitly.
5. Broaden stage/backend support and then pretrained-family validation, before
   extending automatic calibration domains.

This document is a plan. It does not claim attention layout support has already
been implemented or that the attention-L1 numerical issue has been resolved.

## Diagnostic harness status (2026-11-03)

`experiments/placement_throughput/attention_stage_diagnostic.py` now prepares the
bounded first-decode comparison from an existing study's prompt and recorded
trajectory. It runs DRAM and L1 in fresh serial workers under the existing lock,
checks checkpoint/runtime/execution-source identity against the recorded probe,
and captures attention input, projection inputs/outputs, collective outputs, head
creation, rotary, SDPA, head concatenation and attention output. Captures are
untimed and stop deliberately after the first attention invocation. This cannot
replace whole-model numerical admission or trace validation.

Three CPU tests check input equality, matching stage sequences, the unchanged
PCC/NRMSE gates, first-divergence reporting and nonfinite rejection. Hardware
execution has **not** been verified: both launch attempts stopped at lock
acquisition before opening a device. Another user's experiment held the shared
lock; no process or device was disturbed. The blocked setup directories are
`generated/attention-stage-01/qwen15` and `generated/attention-stage-02/qwen15`
under `experiments/placement_throughput/` and contain no numerical captures.

When the shared hardware is idle, run with the verified Metalium Python and a
new output directory (the harness refuses to overwrite one):

```bash
/home/abhi/miniforge3/envs/metalium/bin/python \
  experiments/placement_throughput/attention_stage_diagnostic.py \
  --study experiments/placement_throughput/generated/block-hw-01f9-attempt4/qwen15-interleaved \
  --directory experiments/placement_throughput/generated/attention-stage-03/qwen15
```

After that process succeeds, run the same command with `qwen7b-interleaved` and
a fresh `qwen7b` output directory, serially. Inspect `comparison.json`, per-path
`stages.json`, `identity.json`, `stages.pt`, completion records and logs. A passed
first-block comparison does not resolve the earlier whole-model rejection; if
needed, extend the diagnostic's stage/layer/position coverage before fixing it.
No new sharded attention path or automatic candidate has been implemented yet.
