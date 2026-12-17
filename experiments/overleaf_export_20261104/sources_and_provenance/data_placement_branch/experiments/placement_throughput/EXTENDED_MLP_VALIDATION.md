# Additional MLP cost-model validation

Follow-up: [grid-aware v2 refinement](MLP_COST_MODEL_V2_RESULTS.md) uses these
seen shapes as development data and evaluates six different fresh shapes.

The first version was reviewed and committed locally as `6859fc8bc2` before this
extension. The opt-in profile, its coefficients, production code and automatic
domain were held fixed throughout these new checks. Nothing was pushed.

The new real-input checks passed. The additional shape-prediction gate failed:
the worst latency error is **21.15%**, above the declared 20% limit, and the
smallest shape has a strict winner mismatch in a near tie. This does not justify
expanding the estimator beyond its existing validated Qwen scope.

## New held-out shapes

Three engineering geometries were excluded from both the original fit and its
original held-out evaluation. They use deterministic dense synthetic weights,
BF16 inputs and the same BF4/BF8 reference-MLP performance settings as v1.
These are shape tests, not additional pretrained-model runs. Two input seeds,
five timing blocks of 50 warmed trace replays per accepted case.

| Input width | Hidden width | Largest candidate latency error | Predicted winner | Measured winner |
|---:|---:|---:|---|---|
| 1024 | 4096 | **21.15%** | L1 | DRAM, near tie |
| 2560 | 13824 | 7.23% | L1 | L1 |
| 4096 | 11008 | 2.22% | L1 | L1 |

Of 30 shape/input/candidate cases, 22 passed the numerical gates and eager/trace
comparison; eight were filtered by geometry or capacity. No feasible candidate
failed the numerical gates in this shape suite.

The largest prediction error is the small shape's 4-core/block-2 candidate,
about 0.275 ms measured versus 0.333 ms predicted. The shared affine sharded
formula does not capture this program/geometry regime accurately enough.

For that shape, DRAM and L1 measured about 0.1994 and 0.1997 ms respectively:
a difference of roughly 0.3 microseconds, or 0.15%. The strict winner check fails,
but this difference does not establish a reliable practical advantage for DRAM.
We did not introduce a tie tolerance after seeing the result or refit the
coefficients to turn the additional evaluation into a pass.

## Real inputs from natural-language contexts

Three new contexts cover a science explanation, a programming design question
and a story scene. Their source text is in the orchestrator and canonical results.
Each fixture is tokenized and truncated to exactly 128 tokens, then verified to
round-trip to 128 tokens. They are new validation prompts, not a language-quality
benchmark or a claim that the base model follows their instructions.

For each prompt, a complete 28-layer Qwen2.5-7B DRAM-baseline run captures inputs
and outputs at layers 0, 13 and 27, decode positions 128, 143 and 191. The capture
run disables decode tracing; its throughput is diagnostic and excluded below.

| Candidate | New real-input cases passing | Error versus DRAM |
|---|---:|---|
| DRAM interleaved | 27/27 | baseline |
| L1 interleaved | 27/27 | exact output match |
| 8-core/block-2 | 27/27 | exact output match |

The fixed gates remain PCC >= 0.999, baseline normalized RMS error <= 0.05 and
CPU-reference normalized RMS error increase <= 0.01. Baseline isolated replay
also exactly reproduces every captured full-model output. All 81 accepted real
candidate/input combinations pass the eager/trace comparison. The smaller
sharded grids account for another 54 filtered cases.

This strengthens the evidence for the existing candidate set across new inputs.
It still samples three layers and three decode positions per prompt; it is not
an exhaustive check of all layers, inputs or task accuracy.

## Full-model integration

One fresh process per prompt/configuration, 128 prompt tokens plus 128 generated
tokens, batch 1, N150, reference backend, existing performance precision, tracing
and host sampling. All nine integration tests passed; the three diagnostic
capture runs also passed, for 12 full-model tests in this extension.

| Prompt | DRAM tok/s | Automatic MLP tok/s | Manual 8-core/block-2 tok/s |
|---|---:|---:|---:|
| Science | 26.03 | 26.62 | 17.08 |
| Programming | 26.13 | 26.58 | 17.12 |
| Story | 25.97 | 26.57 | 17.22 |

Automatic selection chose L1 in all 28 layers on each prompt. Printed generated
text from every configuration matched its captured baseline, including sharded
execution. Text equality is not a token-ID comparison or a broader quality score.
These single-repetition measurements support integration and the broad ranking;
they do not establish statistically precise throughput gains.

## Decision and next work

Keep automatic selection opt-in and limited to the current real-Qwen domain.
There is no numerical rejection in these new Qwen cases that requires removing
the accepted 8-core candidate; it remains slower than interleaved. The old
16-core candidates remain excluded based on their earlier numerical failures.

Before widening shape coverage or moving to another backend, refine the latency
model's program/geometry dependence and declare a fresh evaluation split. Consider
grid and per-core tile geometry rather than assuming a single affine sharded
formula covers every regime. Also predeclare how repeated measurements and near
ties will be evaluated; do not retrospectively change this strict result.
These new checks can inform later development, but they must not be reused as
unseen evaluation data once they influence the formula or its fitting.

## Files and reproduction

- [extended_mlp_validation.py](extended_mlp_validation.py): exact-token fixtures,
  sequential capture/replay/integration orchestration and frozen-profile check.
- [collect_mlp_costs.py](collect_mlp_costs.py): adds an explicit additional-shape
  suite; the original default collection matrix is unchanged.
- [summarize_extended_mlp.py](summarize_extended_mlp.py): audits logs, timings,
  numerical gates, baseline output agreement and frozen-profile predictions.
- [extended-mlp-results.json](extended-mlp-results.json): complete additional shape
  and real-input measurements, prediction errors, prompt fixtures, source/log
  hashes, generation comparisons and integration timings.
- Local raw inputs and logs: `generated/extended-validation-attempt1/` (ignored).

Use a fresh output directory on the configured host:

```bash
/home/abhi/miniforge3/envs/metalium/bin/python \
  experiments/placement_throughput/extended_mlp_validation.py \
  --checkpoint /home/corey/models/Qwen2.5-7B \
  --output-dir experiments/placement_throughput/generated/new-extended-validation
python experiments/placement_throughput/summarize_extended_mlp.py \
  --directory experiments/placement_throughput/generated/new-extended-validation \
  --output experiments/placement_throughput/generated/new-extended-summary.json
```

No coefficients, numerical thresholds, production defaults or automatic-domain
settings were changed. The initial version is committed; this extension is left
uncommitted for review.
