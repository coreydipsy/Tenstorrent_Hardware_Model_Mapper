# Context-specific geometry calibration

## Scope

The pushed baseline is 7ab5b05670. Before this study, remote branch identity,
the prior accuracy and profiling evidence, and all 74 current CPU tests were
verified. Keep every existing production profile, kernel and default unchanged.

This study predicts the production MLP under two explicit diagnostic contexts:
one MLP per trace and ten MLPs per trace, both with 50 total MLP evaluations per
timed block. The latter is not a real decoder trace: it repeats one MLP and one
weight set without attention, norm or residual work. No passing result may be
silently installed as a production decoder cost profile.

## Hardware protocol

Use one Wormhole chip, the existing reference MLP/candidate registry, batch 1,
BF16 input, BF4/BF4/BF8 weights and numerical gates. Profiling is disabled.
Use seeds 3101/3102, five blocks of 50 total MLP evaluations, and two independent
sessions. Alternate context, shape and non-baseline candidate order between
sessions; DRAM remains the numerical reference. Every MLP clones the same
persistent input, owns/releases its prepared tensors, and produces the usual
output. Validate the final active-token output against single-MLP eager execution
and check capture/trace agreement before timing. Count actual trace launches:
50 per block for single traces, five per block for ten-MLP traces. Divide the
complete elapsed interval by 50 in both cases. No profiler or stage-sync timing
enters fitting. Retain all numerical rejections and feasibility filters.

## Development and fresh split

Development pairs, all previously observed:
512/2048, 512/4096, 768/4096, 1024/4096, 1024/8192, 1536/8960,
2048/8192, 2560/10240, 3072/10240, 3584/18944, 3840/15360, 4096/18432.

Reserve eight pairs not present in any earlier development, fresh or transition
data: 640/3840, 896/5120, 1280/6400, 1792/10240, 2304/9216,
2560/16384, 3328/11264, 4096/17408. Check pairwise disjointness against recorded
datasets before collection. Collect development first, freeze all coefficients,
then collect fresh data. Do not tune after fresh measurements.

## Predeclared models

Fit each context and residency family separately using nonnegative, relative-
residual least squares. Aggregate seed/session measurements once per geometry
and candidate; candidates must pass every seed/session to enter fitting or
latency comparison. Require DRAM and L1 coverage for each shape and context.

The baseline uses affine total quantized weight MB for DRAM/L1, and per-grid
intercepts plus a shared weight-MB/core slope for sharded execution.

The geometry model uses:

- DRAM/L1: intercept, gate/up quantized weight MB divided by
  `min(hidden_tiles, worker_count)`, down weight MB divided by
  `min(input_tiles, worker_count)`, and hidden tiles divided by
  `min(hidden_tiles, worker_count)`.
- Sharded: one intercept per grid, total weight MB/core and hidden tiles/core.

The capped tile counts are parallelism proxies, not measured program core counts
for every unseen geometry. Require full-rank fit matrices and nonnegative finite
parameters. Report leave-one-geometry-out diagnostics. Compare frozen v3 on the
single-trace context as an additional diagnostic; applying it to packed traces
is explicitly an unsupported-transfer comparison.

## Gates and verification

For each context, require worst fresh geometry-model latency error <=15%, worst
and mean absolute relative error no higher than the per-context byte baseline,
and selected measured latency <=1.01 times the fastest admitted candidate for
every shape. Report strict winners and seed/session regret separately. A failed
context remains failed; do not refit it on evaluation data or broaden scope.

Implement an experiment-only scorer that requires an explicit known context and
rejects unknown contexts, stale runtime/execution/registry identities, malformed
coefficients and shapes outside the declared 512–4096/2048–18944 range. Its file
format must not be accepted by the production profile loader. CPU tests check
feature dimensions/units, scoring versus matrix prediction, invalid context/data
and existing-production-profile preservation. Independently recompute metrics
and data/source hashes from saved evidence. No agents or deployment are required.

If it passes, the next proposal is a new production-decoder-trace calibration
and validation study. If it fails, preserve the evidence and inspect the failed
contexts before another formula is proposed. Do not claim a model throughput
improvement from this component study. New work stays local and uncommitted.
