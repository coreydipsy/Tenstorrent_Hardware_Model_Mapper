# Diagnose small-shape error and improve the bounded estimator

The new opt-in profiles improve latency prediction in the declared range, while
preserving both old profiles and default behavior. The original unrestricted
refinements failed; only the separately declared bounded study passed. No kernels,
memory layouts or numerical tolerances changed.

## What the measurements establish

The known 512/2048 8-core case measured 0.181530, 0.179305 and 0.180056 ms in
three independent device-open sessions, with the middle session reversing shape
and non-baseline candidate order. Its session range was 1.24% of the median,
far below the approximately 20% v2 prediction error. This is a repeatable
estimator limitation, rather than an error explained by the observed timing noise.

The existing formula uses fixed per-grid overhead plus quantized weight MB/core.
Additional small shapes exposed latency discontinuities that this smooth formula
cannot represent. Matched-size probes demonstrate that size alone is insufficient:

| Input / hidden | Total quantized MLP weights | Median DRAM latency |
| --- | ---: | ---: |
| 128 / 4096 | 1,146,880 bytes | 0.180145 ms |
| 256 / 2048 | 1,146,880 bytes | 0.057865 ms |
| 1024 / 512 | 1,146,880 bytes | 0.061279 ms |

These comparisons implicate missing geometry/program-regime information. They do
**not** prove a particular matmul kernel, transfer or hardware mechanism causes
the difference. Timed trace latency contains host dispatch and device work;
device-kernel profiling remains necessary for that physical attribution.

Very narrow L1 cases also failed the unchanged numerical gates: 128/4096,
256/2048 and 256/4096, on some or all seeds. These are existing-backend behavior
on newly tested geometries, not consequences of changed placement kernels. All
ten failed cases are retained and excluded; those geometries are outside the
new predictor's claimed range and outside the existing automatic model domains.

## Study design and the failed initial attempt

The [initial plan](../../docs/data-placement/mlp-accuracy-refinement-plan.md)
predeclared affine refitting versus a per-grid sharded latency floor, three
development sessions and eight untouched evaluation pairs. Synthetic inputs,
weights, precision, five blocks of 50 warmed trace replays and numerical gates
match the earlier studies.

Both unrestricted formulas failed development selection regret (worst 2.31%,
above the 1% gate), and had approximately 73.5% worst latency error. New fast
tiny cases pulled the affine intercepts down and damaged predictions elsewhere.
The initial floor did not solve the multiple regimes. These results are preserved
in `frozen_fit.unrestricted_rejected_fits` in the results JSON.

An optimizer start also hit its evaluation limit. Before any held-out data were
collected, a solver-only correction raised its budget and accepted the best
converged start rather than requiring every start to converge. Old/new runner
hashes and the reason are preserved in `initial_implementation_amendment`.
No formula, split or acceptance threshold changed in that correction.

## Explicit bounded amendment

The [amended plan](../../docs/data-placement/mlp-bounded-refinement-plan.md)
was frozen before any reserved measurements. It limits the new prediction claim
to input widths **512–4096** and hidden widths **2048–18944**. These bounds are
necessary restrictions, not a guarantee for every shape inside the rectangle.
Runtime automatic selection remains limited to the two existing exact model,
precision, batch, mesh and runtime domains.

All earlier evaluation shapes become development evidence for this revision.
The bounded fit uses 29 geometry pairs, with repeated geometry/candidate data
aggregated once to avoid overweighting repeated small shapes. The matched-size
transition probes are diagnostic and do not enter this fit. The same two formula
hypotheses were compared; the floor version alone passed development regret.
Its leave-one-geometry-out mean error was 4.33%, with a 19.26% worst diagnostic
error. That remaining worst case is not hidden by the average.

For sharded candidates the selected formula is:

```text
latency = max(grid_intercept + shared_slope * weight_MB_per_core, grid_floor)
```

The fitted total-latency floors are 0.217100 ms (2 cores), 0.187890 ms (4 cores)
and 0.184155 ms (8 cores). DRAM and L1 interleaved retain affine formulas, refitted
on bounded development data. The floors are empirical totals, not kernel timings.

## Fresh frozen evaluation

All eight original reserved pairs were measured in two new sessions. Seven are
inside the amended bounds; 384/1536 is reported separately as out of domain and
does not count as a passing accuracy case. No fresh measurements entered fitting.

| Metric on the same seven bounded pairs | Frozen v2 | Revised fit |
| --- | ---: | ---: |
| Worst candidate latency error | 16.22% | **12.12%** |
| Mean absolute relative error | 5.36% | **3.73%** |
| Strict fastest-candidate matches | 7/7 | 5/7 |
| Worst selected-placement regret | 0% | 0.240% |

The revised fit met the declared <=15% error, nonregression in worst/mean error,
and <=1% regret gates. Its two different choices were near ties: DRAM instead
of sharded-8 for 512/3072 (0.070% regret), and DRAM instead of L1 for 768/5120
(0.240%). Worst individual session/seed regret was 0.718%; worst session-pooled
regret was 0.287%. Better latency estimates did not improve strict winner count,
and this is not a throughput improvement claim.

On the repeated known weak geometry, worst candidate prediction error fell from
19.98% to 4.40%. This is development-data improvement; the seven fresh pairs
provide the separate generalization check.

Across the seven measurement sessions, 650 candidate/input cases were recorded:
532 passed, 108 were filtered before execution, and the ten narrow L1 cases
failed numerical gates. Both fresh sessions had 60 passed and 20 filtered cases
across all eight shapes, with no numerical rejections.

## Real-input and full-model verification

The new coefficients were evaluated on all 27 previously captured real inputs
per model. Numerical eligibility was reused only because production execution
sources, programs and dtypes did not change. These are existing real-input
datasets, not new held-out evidence.

| Existing real-input set | v2 worst error | Revised worst error | Revised regret |
| --- | ---: | ---: | ---: |
| Qwen2.5-7B | 6.97% | 7.17% | 0% |
| Qwen2.5-1.5B | 6.37% | 4.90% | 0% |

The slight Qwen7B regression is retained and reported. The revised fit is not
universally more accurate. Both sets passed the predeclared 15%/1% gates.

Four fresh full-model hardware runs compare DRAM and the new automatic profile
for both base models, each with exactly 128 prompt and 128 decode tokens. All
passed trace execution, logged L1 interleaved selection in all 28 layers, and
matched their model's printed DRAM output. Printed equality is not token-ID
equality or a language-quality evaluation. One run per configuration is an
integration check, not a statistically controlled throughput comparison.

## Implementation, verification and use

`cost_model/mlp_execution.py` adds schema 3, nonnegative per-grid floors and
explicit prediction bounds. Schemas 1/2 retain their exact formulas. Invalid
floors, bounds or schema/formula combinations fail clearly; out-of-range new
predictions are rejected. Manual choices and unsupported-domain fallback remain
unchanged. No automatic model domain was expanded.

Two separate new opt-in profiles are supplied:

- `cost_model/calibration/mlp_execution_wormhole_v3.json`: Qwen2.5-7B.
- `cost_model/calibration/mlp_execution_wormhole_v3_qwen15.json`: Qwen2.5-1.5B.

These are a new fitted model revision, not successive runtime modes. For example:

```bash
export AUTO_SHARD_MLP_COST_MODEL="$PWD/models/tt_transformers/tt/auto_shard/cost_model/calibration/mlp_execution_wormhole_v3.json"
```

Leave manual placement environment variables unset for automatic selection.
Existing profiles and defaults remain byte-for-byte unchanged.

The experiment helpers separate diagnosis (`refine_mlp_accuracy.py` and
`probe_mlp_transition.py`), the bounded freeze/evaluation (`refine_bounded_mlp.py`),
real-input/full-model gating (`integrate_mlp_accuracy.py`), and independent
arithmetic verification (`audit_mlp_accuracy.py`). Recorded data live in:

- [mlp-accuracy-refinement-results.json](mlp-accuracy-refinement-results.json):
  all development, transition and fresh data, failed hypotheses and bounded fit.
- [mlp-accuracy-integration-results.json](mlp-accuracy-integration-results.json):
  both exact-domain profiles, real-input evaluations and fresh model runs.
- [mlp-accuracy-audit.json](mlp-accuracy-audit.json): independently recomputed
  formulas, medians, errors, choices, repeatability and source/profile hashes.

The independent audit computes predictions directly from weight bytes and
coefficients rather than calling the production scorer. It checks legacy source
hashes against the preceding commit and the new scorer against integration
records. It reproduced the saved metrics. **70 CPU tests passed**, including
floor/bounds/schema validation, legacy formula equality, actual shipped profiles,
separate model scopes and fitting checks against known synthetic floors.

To inspect the saved release artifacts with the installed Metalium environment:

```bash
python experiments/placement_throughput/audit_mlp_accuracy.py --output /tmp/new-accuracy-audit.json
python -m unittest discover -s models/tt_transformers/tt/auto_shard/tests/residency -p 'test_*.py'
python -m unittest experiments.placement_throughput.test_mlp_accuracy \
  experiments.placement_throughput.test_unseen_shapes \
  experiments.placement_throughput.test_checkpoint_files
```

The recorded measurement directories under `generated/accuracy-*` are local and
ignored; the JSON evidence embeds their numerical data and provenance. Replaying
an old frozen collection requires its recorded source versions; the later scorer
change is separately verified by the integration artifact. Use idle hardware and
the existing shared lock for any new collection. No reset, commit or push was
performed as part of this refinement.
