# Small-shape/grid refinement: predeclared evaluation

The v1 additional evaluation failed its strict gate: maximum error 21.15%, plus
a strict winner mismatch in a 0.15% near tie. Preserve that result and the v1
profile. Production kernel programs, numerical gates, default behavior and the
automatic Qwen-only domain remain unchanged.

## Development and formula

All nine previously seen shapes are now development data, including the old
held-out and additional probes. They are no longer unseen evaluation evidence.
Fit nonnegative coefficients using relative-residual NNLS. Keep the affine DRAM
and L1 formulas, refitted on all development shapes. For sharding, replace the
single fixed-overhead term with one intercept per supported row grid (2/4/8 cores),
and retain a shared slope on quantized weight MB per selected core. This is four
sharded parameters, not independent slope/intercept fits on sparse grid groups.
Report development residuals and leave-one-shape-out diagnostics honestly.

This is a prediction-model hypothesis about grid dependence, not a claim that
device counters have established the physical cause of kernel inefficiency.

## Fresh evaluation shapes

Declare these six engineering probes before collecting any of their timings:

| Input width | Hidden width |
|---:|---:|
| 768 | 3072 |
| 1024 | 6144 |
| 1536 | 6144 |
| 2048 | 12288 |
| 3072 | 12288 |
| 4096 | 16384 |

Use the unchanged production reference MLP and curated candidate registry,
single chip, batch 1, BF16 input, BF4 gate/up weights and BF8 down weights.
Use two deterministic input seeds and five blocks of 50 warmed trace replays.
Filter invalid geometry and L1 envelopes first. Only candidates passing both
seeds' fixed numerical gates enter latency evaluation.

Freeze coefficients before collection. Do not fit to these six shapes, change
the split, or relax criteria after seeing their results.

## Acceptance

- Worst fresh candidate latency error <= 20%.
- Report strict fastest-candidate matches separately.
- Require selected-candidate measured latency <= 1.01 times the fastest accepted
  measured latency for every shape (selection regret <= 1%). This tolerance is
  declared before the new measurements; it does not convert the old v1 failure
  into a pass or establish statistical confidence about a near tie.
- If either threshold fails, retain the candidate as an experiment and do not
  mark the refined profile eligible for runtime selection.
- Reuse existing real-Qwen numerical evidence only if execution sources, precision
  and candidate programs remain unchanged. Verify final opt-in runtime selection
  on the full Qwen model and preserve manual precedence and scope guards.

## Compatibility and verification

Support v1 and v2 profiles explicitly; schema/formula mismatches and nonfinite or
negative coefficients must fail clearly. Test grid-specific scoring, missing grid
entries, v1 compatibility and domain/manual fallback. Keep v1 JSON unchanged.
Even a passing fresh evaluation does not broaden the production domain or change
defaults. Record complete data, frozen coefficients, errors and selection regret.
No commit or push is part of this refinement task.
