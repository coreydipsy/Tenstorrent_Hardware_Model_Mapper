# Qwen default-policy DP ranking

The revised code originated on `long-context-runs` and is now consolidated
on `main` with the optional memory-first and max-TP objectives. The original
benchmark execution copies remain unchanged. See `experiments/HANDOFF.md`
for the source and evidence boundaries of this integration.

`FORCE_HOST_SAMPLING` remains unset. Normal vocabulary and mesh rules determine
host fallback versus device sampling; the experiment does not force either path.

Three mismatches are corrected:

1. Pre-open ranking now uses the same MLP padding helper as `ModelArgs`.
   Qwen2.5-7B's logical width 18,944 becomes 19,456 on two chips and 20,480 on
   four. Candidate memory checks use that width too. Runtime padding is unchanged.
2. The static prediction mirrors `cost_model_analytical`'s actual normalized axis
   reports, including inactive parent axes. Logged GB/s weights were (12.5,150)
   for a standalone 1x2, (100,25) for 2x2 and the 1x4 ring, and (50,12.5) for a
   1x2 carved from the ring at DP2. Normalize these to the same `BETA` as the
   live placement optimizer. These are Boromir-specific reports, not universal
   physical bandwidths. Nominal cable-class `_LINKS` is retained separately.
3. Charge 3 ms per additional replica per decode step on the host-sampling path.
   This is a whole-model synchronization/readback residual. It includes effects
   not separately identifiable in end-to-end timings; it is not an isolated
   measurement of CPU argmax or a multiplier on all device compute.

Predictions within 1% prefer fewer chips, then fewer replicas. This is an explicit
uncertainty rule, not an assertion that a sub-percent prediction is measured truth.
The older sampling calibration itself has residuals up to 2.1%. Returned costs
are unchanged; rank order can therefore differ from strict numerical cost order.
There is no model-name/mesh winner lookup and no runtime access to result files.

Calibration evidence is `experiments/qwen_default_sampling_20261026/` in the main
checkout. Only repetition 1 is used for the new synchronization constant. At
global batches 2,4,8,16,32, the matched 1x2 DP2 minus DP1 decode increments were
2.85, 2.71, 2.80, 3.86, 2.63 ms. Their median is 2.80 ms, rounded to 3 ms.
The increments also change micro batch, so this is a conservative lumped estimate.
Repeats 2/3 are retrospective checks, not independent workload validation.

CPU execution of the actual demo's host preparation, with accelerator APIs
replaced by exceptions, recovers the previous measured winner at all eight
global batches: 1x2/DP1 for 1–32, 1x2/DP2 for 64, 1x1/DP4 for 128. Unlike the
original DP sweep's 824-token sizing proxy, the new run tokenizes the real
71–109-token prompts before ranking (99 tokens for batch 1).

A fresh 126-run DP sweep (all 42 supported plans, three fresh processes each)
is queued before 105 default-policy no-DP long-context runs. The latter preserve
all seven original Qwen cases and four forced mesh baselines plus AUTO. Sources,
manifests, and prompts are frozen by SHA256. Each attempt clears only its own
tensor cache and performs a fresh Ethernet heartbeat preflight. Existing bounded
timeouts/retries and idle-guarded reset recovery remain in force.

The DP sweep must have complete successful coverage and AUTO within 1% of the
best median decode throughput at each batch before long-context execution starts.
Failures defer the second suite for inspection. Both decode throughput and the
prefill-plus-decode timed-phase proxy are retained; they are different objectives.
The ranking remains an approximation: batch scaling of the fixed sampling cost,
other shared-resource contention, and the context extension need further validation.
