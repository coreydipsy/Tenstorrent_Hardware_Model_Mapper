# Context-specific geometry calibration

Both predeclared contexts passed their frozen evaluation gates on eight new
geometry pairs. Geometry features helped most for ten-MLP traces. This produces
an **experiment-only estimator**, not a new production decoder profile or a
model-throughput improvement claim. Existing kernels, profiles and defaults
remain unchanged.

The [plan](../../docs/data-placement/mlp-context-calibration-plan.md) was frozen
before collecting development data. The pushed baseline was independently
verified as `7ab5b05670`. The previous accuracy and profiling audits and all
74 then-current CPU tests passed before new work started.

## Two explicit, equal-work contexts

| Context key | MLPs in each trace | Trace launches per timed block | Total MLPs |
| --- | ---: | ---: | ---: |
| `single_trace_50` | 1 | 50 | 50 |
| `packed10_trace_50` | 10 | 5 | 50 |

Both use unprofiled execution, five timing blocks, two input seeds and two
independent device sessions. Shape, non-baseline candidate and context order
are reversed in the second session. Each MLP clones the same persistent input
source and releases intermediate outputs. Final active-token output must exactly
match single-MLP eager execution before timing. Both complete elapsed intervals
are divided by 50; the packed denominator is not divided a second time.

The production reference MLP and existing five candidate programs run on one
Wormhole chip with an 8x8 worker grid, batch 1, BF16 input, BF4/BF4/BF8 weights
and unchanged numerical gates. Synthetic weights use the same deterministic
generation as earlier studies. The local Qwen7B checkpoint supplies performance
configuration, not pretrained weights for these measurements.

## Split, fit and coverage

Twelve previously observed pairs supply new context-matched development data.
Eight evaluation pairs were verified disjoint from all 47 previously measured
pairs and the development set:

640/3840, 896/5120, 1280/6400, 1792/10240, 2304/9216,
2560/16384, 3328/11264 and 4096/17408.

Coefficients were frozen before either fresh session. Every candidate must pass
all four seed/session cases to enter a comparison. Each shape/context retains
both DRAM and L1 baselines. Of 800 recorded candidate/input/context/session
cases, **560 passed** and **240 were filtered** by geometry, program divisibility
or the L1 envelope. None was numerically rejected. Numerical gates, exact trace
agreement, timing medians and total-work normalization were checked independently.

Two formulas were fixed in advance and fitted independently per context:

- **Byte baseline:** affine quantized weight MB for interleaved execution;
  per-grid intercepts plus weight MB/core for sharding.
- **Geometry model:** interleaved gate/up weight MB divided by capped hidden
  tile count, down weight MB divided by capped input tile count, and activation
  tiles per capped output parallelism, plus an intercept. Sharding uses per-grid
  intercepts, weight MB/core and hidden tiles/core.

The capped tile counts are parallelism proxies, not measurements of every
auto-selected matmul program. Relative-residual nonnegative least squares is
used throughout; full-rank development and leave-one-geometry-out matrices were
verified. Coefficients are empirical predictors, not physical bandwidth values
or a uniquely identified decomposition of kernel costs.

## Frozen fresh results

The primary comparison uses the same development data and fresh timings for
both formulas, rather than comparing results from different measurement contexts.

| Context / formula | Worst latency error | Mean absolute relative error | Exact winners | Worst selection regret |
| --- | ---: | ---: | ---: | ---: |
| Single MLP / byte baseline | 12.78% | 4.33% | 7/8 | 0.256% |
| Single MLP / geometry | **11.14%** | **3.99%** | 7/8 | 0.256% |
| Ten MLPs / byte baseline | 15.35% | 5.93% | 8/8 | 0% |
| Ten MLPs / geometry | **7.33%** | **2.99%** | 8/8 | 0% |

Both geometry contexts met the <=15% worst-error gate, nonregression against
their context-matched byte baseline in worst/mean error, and <=1% selection
regret on every evaluation pair. The single-trace mismatch is 896/5120: L1 was
predicted, while DRAM was 0.256% faster on the pooled metric. Worst individual
session/seed regret was 0.402%; packed selection regret was zero on every sample.
Every packed winner was L1 interleaved, so this result does not establish sharded
L1 as a new full-model winner.

Development cross-validation remains a limitation. Single-trace geometry had
5.50% mean and 21.32% worst leave-one-geometry-out error, versus 4.93% and 13.28%
for the byte baseline. Packed geometry improved those diagnostics to 3.63% mean
and 9.77% worst, versus 9.49% and 30.10%. The fresh set supports the declared
result, but does not establish uniform improvement across all geometries.

## Why context matters

As an additional diagnostic, frozen v3 predictions were compared with these
measurements. On single-MLP traces, worst/mean errors were 13.25%/4.74%.
Transferring the same predictions to packed traces gave 80.72%/17.04%.
The latter is **unsupported transfer**, not an approved use of v3 or evidence of
a new production regression. It illustrates why component trace calibrations
cannot be treated as universal kernel latencies.

A ten-MLP trace repeats one MLP and weight set. A production decoder contains
different layer weights, norm, attention, residuals, other live allocations and
different launch boundaries. This study does not validate that decoder context.
The existing full-model v3 correctness/selection evidence remains unchanged.

## Implementation and independent verification

- `collect_mlp_contexts.py`: explicit contexts and equal-work collection with
  per-seed numerical checks, launch counts and trace agreement.
- `mlp_context_model.py`: pure feature/scoring functions, constrained fitting
  and an explicit-context diagnostic API. It rejects stale identities, unknown
  contexts, malformed coefficients and out-of-range shapes. Candidate geometry/
  capacity filtering remains required before selection, as done in this study.
- `calibrate_mlp_contexts.py`: split/source freeze, collection orchestration,
  fit/cross-validation, coefficient freeze and fresh gates.
- `verify_mlp_contexts.py`: recomputes feature formulas directly, independently
  pools raw timing samples, checks full eight-pair coverage and both baselines,
  and reproduces errors, winners, seed regret and gates. It also checks the
  diagnostic API agrees with independently calculated predictions.
- Eight new CPU tests cover feature units, known synthetic fits, context/identity
  guards, failed contexts, malformed/invalid data, missing sessions, fresh split
  integrity and rejection by the production profile loader. Together with the
  unchanged 74 preflight tests, **82 CPU tests passed** during this task.

The experimental schema is `mlp_context_experiment_v1`, deliberately rejected by
the production calibration loader. The profile in the evidence below is not a
file to pass to `AUTO_SHARD_MLP_COST_MODEL`. No v4 production profile is created.

Evidence:

- [mlp-context-calibration-results.json](mlp-context-calibration-results.json):
  raw development/fresh collections, frozen formulas, identities, diagnostics,
  gates and the experiment-only profile.
- [mlp-context-calibration-audit.json](mlp-context-calibration-audit.json):
  independently verified metrics, case counts, source/data hashes and choices.

To verify saved evidence with the installed Metalium Python:

```bash
python experiments/placement_throughput/verify_mlp_contexts.py \
  --results experiments/placement_throughput/mlp-context-calibration-results.json \
  --output /tmp/context-audit.json
python -m unittest experiments.placement_throughput.test_mlp_contexts
```

For a fresh reproduction, use an unused directory and the same configured
Metalium environment, with profiler flags unset:

```bash
python experiments/placement_throughput/calibrate_mlp_contexts.py prepare \
  --directory /tmp/context-reproduction --checkpoint /home/corey/models/Qwen2.5-7B
python experiments/placement_throughput/calibrate_mlp_contexts.py collect-dev --directory /tmp/context-reproduction
python experiments/placement_throughput/calibrate_mlp_contexts.py fit --directory /tmp/context-reproduction
python experiments/placement_throughput/calibrate_mlp_contexts.py collect-fresh --directory /tmp/context-reproduction
python experiments/placement_throughput/calibrate_mlp_contexts.py evaluate \
  --directory /tmp/context-reproduction --output /tmp/context-results.json
```

The recorded runs are under `generated/context-calibration-attempt1`; their logs
are local. Reproduction repeats this fixed split; future refinement must count
these eight evaluation pairs as already seen. All hardware collection retained
the shared idle lock and ownership checks and performed no device reset.

The next proposed study is calibration within actual pretrained decoder traces,
followed by frozen evaluation on separate decoder workloads before runtime
integration. This work remains experimental. Its collectors, frozen data and
audit are published with the [consolidated experiment summary](../../docs/data-placement/experiment-summary.md);
publication does not promote the estimator into production.
