# Local MLP execution cost model

## Goal and scope

Extend auto-shard with an opt-in local decode MLP candidate scorer. Preserve the
existing cross-chip estimator and default execution. Start with one Wormhole
chip, reference MLP, batch 1, padded height 32, BF16 input, BF4 gate/up weights,
BF8 down weights and the existing performance compute settings. Keep prefill,
attention, residual placement, KV and weights unchanged.

## Methodology

1. Represent residency, layout, grid, gate/up and down contraction blocks,
   output subblock and tensor budget as a complete immutable execution candidate.
   Make block settings explicit in the production sharded path; retain defaults.
2. Collect production-path trace timings for DRAM and L1 interleaved and feasible
   row grids of 2/4/8 cores using block/subblock 2. Filter geometry and conservative
   L1 capacity before execution; apply the existing fixed numerical thresholds
   before admitting timings. Preserve rejected measurements.
3. Cover actual MLP dimensions of Qwen 0.5B/1.5B/3B/7B, Phi-3.5-mini and Llama
   8B. Use deterministic dense synthetic weights and BF16 inputs for shape timing;
   this does not require a gated Llama checkpoint. Keep the prior real Qwen
   captures and full-model evidence as a separate integration/accuracy gate.
4. Declare Qwen 3B and Llama 8B as held-out shapes before collection. Fit separate
   nonnegative affine latency formulas for DRAM interleaved, L1 interleaved and
   row-sharded execution. Use quantized weight bytes (per selected core for
   sharding) and fixed execution overhead; report fit and held-out residuals.
5. Evaluate both latency error and winner selection on held-out shapes. Do not
   change the split or thresholds after seeing results. Record runtime/source
   hashes, precision, input seed, timings, candidate eligibility and rejection
   reasons. A failed model evaluation cannot enable automatic selection.
6. Add an opt-in scorer with a versioned calibration file. Require compatible
   hardware/runtime, phase, shape, precision and program scope. Keep automatic
   selection restricted to real-input-validated Qwen 7B geometry initially;
   synthetic numerical checks alone do not approve other real models.
7. Verify CPU scoring/eligibility/fallback behavior, rerun real-input validation
   through the production block settings, and confirm full-Qwen integration.

## Plan verification

- Existing `cost_models.py` prices cross-chip placement. Local selection is a
  separate stage after chip placement; do not add measured total MLP time on top
  of its existing compute estimate and count the same work twice.
- Existing sharded execution hard-codes block/subblock 1. A cost model returning
  an 8-core grid without block/subblock 2 would run a different, unvalidated program.
- Geometry checks must include per-projection contraction and output divisibility,
  subblock hardware limits and the existing tensor/workspace envelope.
- Prefill and decode differ; these timings must never price prefill. Multi-chip
  collectives are absent from the data and remain outside this model.
- Manual choices take precedence. Unknown or incompatible calibration, unsupported
  workloads and unvalidated domains retain existing behavior; malformed opt-in
  calibration is reported rather than silently treated as trustworthy.
- Fit excludes entire held-out shapes. Same-shape layer splits from the earlier
  exercise are useful checks but do not demonstrate cross-shape prediction.
- Synthetic dense-weight timings measure the real kernels for those shapes;
  they do not establish full-model numerical quality. Real Qwen evidence remains
  necessary before enabling that runtime domain.

## Acceptance and reporting

Keep numerical thresholds PCC >= 0.999, baseline NRMSE <= 0.05 and CPU-reference
NRMSE increase <= 0.01. Reject a candidate if any collection seed fails. Use
three timing blocks or more and exclude compilation. Report held-out latency
errors with a target of <= 20% and winner choices; failure is evidence to refine
the model, not permission to broaden its automatic domain. Initial production
selection additionally requires all held-out winners correct and compatible
real-input Qwen validation. Outside the validated/calibrated domain, fall back.

Implementation and measurements remain local. No commit or push is part of this task.
