# Grid-aware MLP estimator refinement

The refined estimator passed a fresh six-shape evaluation: maximum latency
error **14.73%**, all six strict winners correct, zero measured selection regret.
On those same shapes, frozen v1 has **20.38%** maximum error and also selects all
six winners. The improvement is prediction accuracy, not an observed change in
the best execution choice for the tested Qwen model.

V1's additional-shape failure remains recorded. No old evaluation is relabeled
as a successful held-out check. V1's profile is unchanged, and v2 is a separate
opt-in profile with the same runtime domain and numerical eligibility.

## Formula and development split

The [predeclared plan](../../docs/data-placement/mlp-cost-model-v2-plan.md) treats
all nine previously seen shapes as development data. That includes v1's original
held-out shapes and the three probes from its failed additional evaluation.
None of those shapes counts as fresh evidence for v2.

The interleaved DRAM and L1 estimates remain affine in total quantized weight MB,
refitted on the development set. Sharded execution uses:

```text
time_ms = grid_intercept_ms[cores] + slope_ms_per_mb * weight_MB / cores
```

The three supported row grids (2x1, 4x1, 8x1) have separate fixed-overhead terms
and share one weight-size slope. This adds two parameters relative to the old
sharded formula. It avoids fitting a separate slope on each sparsely sampled
grid. Coefficients are fitted by nonnegative least squares on relative residuals.
This is a prediction hypothesis about grid dependence; it is not a claim that
device counters have identified the physical cause of kernel behavior.

| Family | Intercept ms | Slope ms/MB |
|---|---:|---:|
| DRAM interleaved | 0.161813 | 0.00401620 |
| L1 interleaved | 0.162758 | 0.00384581 |
| Sharded 2-core | 0.151196 | 0.07527518 |
| Sharded 4-core | 0.109919 | 0.07527518 |
| Sharded 8-core | 0.122344 | 0.07527518 |

The worst development residual is 16.02%. Leave-one-shape-out development
diagnostics still reach **21.48%**. That diagnostic is a remaining warning about
sparse regimes, not a passed acceptance criterion or a fresh evaluation. These
results do not establish a universal estimator.

## Fresh evaluation

These six geometries were declared before collecting their timings. The fit,
coefficients and input sources were hashed before hardware collection and were
not changed after seeing the new results. Same production reference MLP,
single chip, batch 1, padded height 32, BF16 inputs, BF4 gate/up and BF8 down
weights, two deterministic inputs, five blocks of 50 warmed trace replays.
Weights are synthetic dense tensors; this is not a six-model language benchmark.

| Input width | Hidden width | Largest v2 candidate error | Predicted/measured winner |
|---:|---:|---:|---|
| 768 | 3072 | 12.23% | DRAM / DRAM |
| 1024 | 6144 | 7.25% | L1 / L1 |
| 1536 | 6144 | 5.73% | L1 / L1 |
| 2048 | 12288 | 14.73% | L1 / L1 |
| 3072 | 12288 | 1.12% | L1 / L1 |
| 4096 | 16384 | 4.65% | L1 / L1 |

Of 60 screened cases, **42 passed** the fixed numerical gates and exact eager/
trace comparison; **18 were filtered** for geometry or L1 capacity. Both seeds
must pass before a candidate contributes its median latency to evaluation.
No feasible candidate failed the numerical thresholds in this suite.

Acceptance was declared as maximum latency error <= 20% and selection regret
<= 1% on every shape. Strict winner matches are reported independently. V2
passed with 14.73% maximum error and 0% regret; all six strict winners match, so
the near-tie allowance is unused. It does not retroactively change the old
additional evaluation's strict failure.

Sharded-only worst error is 12.23%; the overall 14.73% worst case is now DRAM
interleaved. More detailed interleaved program/shape behavior remains unmodeled.

## Production integration and compatibility

The loader supports schema 1 and schema 2 explicitly. V1 continues using its
single intercept. V2 requires exactly the 2/4/8-core intercept entries; malformed,
missing, negative, nonfinite or schema-mismatched terms are rejected.

Kernel programs and the execution-source hashes used by numerical validation
are unchanged. V2 reuses the real-Qwen numerical evidence, including the three
natural-language contexts; it does not claim fresh numerical coverage of every
layer or another real model. The Qwen-only scope, dtype/kernel/runtime/grid checks,
manual precedence, DRAM input boundary and default-off behavior remain intact.

Full-model Qwen2.5-7B, 28 layers, science prompt, 128 input tokens plus 128 generated
tokens, reference backend, performance precision, N150, batch 1, tracing and host
sampling. Three fresh processes per row, second pass reversed. All **nine tests
passed**:

| Configuration | Run 1 tok/s | Run 2 | Run 3 | Median |
|---|---:|---:|---:|---:|
| Existing DRAM default | 26.09 | 26.13 | 25.73 | 26.09 |
| V1 cost-selected MLP | 26.71 | 26.52 | 26.39 | 26.52 |
| V2 cost-selected MLP | 26.65 | 26.52 | 26.46 | 26.52 |

Both versions chose L1 in all 28 layers on every automatic run. Their generated
text matched DRAM in each repetition. No throughput advantage of v2 over v1 is
claimed: both select the same execution. Text equality is not a broad quality
benchmark. All **52 CPU residency/estimator tests pass**, including the added
schema/grid-intercept checks.

## Files and use

- [refine_mlp_costs.py](refine_mlp_costs.py): development fit, frozen-coefficient
  manifest, fresh shape collection and independent evaluation.
- [mlp-v2-results.json](mlp-v2-results.json): full development diagnostics, fresh
  timings, paired v1/v2 evaluation, integration results and source/log hashes.
- [V2 profile](../../models/tt_transformers/tt/auto_shard/cost_model/calibration/mlp_execution_wormhole_v2.json):
  coefficients, evaluation and unchanged runtime scope.
- `mlp_execution.py`: schema-compatible grid-aware scoring; execution kernels
  and existing v1 profile remain unchanged.
- Local intermediate evidence: `generated/mlp-v2-refinement-attempt1/` and
  `generated/qwen-v2-refinement-integration/` (ignored by git).

To request v2 explicitly for a compatible reference-auto-shard run:

```bash
export AUTO_SHARD_MLP_COST_MODEL="$PWD/models/tt_transformers/tt/auto_shard/cost_model/calibration/mlp_execution_wormhole_v2.json"
```

Leave manual activation/MLP overrides unset when requesting automatic selection.
The v1 path still works. With no variable set, existing execution remains the
default. Runtime eligibility has not been broadened to the six synthetic shapes.

To reproduce with a fresh directory, use the configured environment described
by the original collector and runner:

```bash
/home/abhi/miniforge3/envs/metalium/bin/python experiments/placement_throughput/refine_mlp_costs.py \
  fit --directory experiments/placement_throughput/generated/new-v2-study
/home/abhi/miniforge3/envs/metalium/bin/python experiments/placement_throughput/refine_mlp_costs.py \
  collect --directory experiments/placement_throughput/generated/new-v2-study \
  --checkpoint /home/corey/models/Qwen2.5-7B
/home/abhi/miniforge3/envs/metalium/bin/python experiments/placement_throughput/refine_mlp_costs.py \
  evaluate --directory experiments/placement_throughput/generated/new-v2-study
```

No commit or push was performed for this refinement. The pending additional
validation from the preceding turn remains present separately.
