# Qwen default-policy DP mismatch investigation

The discrepancy is **global batch 16**, not a missing run: AUTO selected **1×2 / DP1 / microbatch16**, while **2×2 / DP1 / microbatch16** has the highest median decode throughput. All126 runs succeeded; the previous failed G32 /1×2 /DP2 repetition was recovered. Both G16 alternatives use host fallback under the default sampling policy.

| G16 measurement | AUTO 1×2 / DP1 | Forced 2×2 / DP1 |
|---|---:|---:|
| Repeat1 throughput (tok/s) | 523.98 | 520.55 |
| Repeat2 throughput (tok/s) | 515.19 | 509.02 |
| Repeat3 throughput (tok/s) | 519.25 | 520.23 |
| Median throughput (tok/s) | 519.25 | 520.23 |
| Mean throughput (tok/s) | 519.473 | 516.600 |
| Median timed-phase proxy (ms) | 6584.95 | 6553.08 |

The median throughput gap is **0.98 tok/s**: AUTO is **0.1884% below best**, or the alternative is0.1887% above AUTO. Only1 of the3 same-index repetition comparisons favors2×2; the mean instead favors1×2. Removing one observation from each group can reverse the median winner. An exhaustive descriptive bootstrap of the three observations gives a2×2 win fraction0.549 and a95% percentile range of−14.96 to+5.36 tok/s for its throughput advantage. With only three repeats this is an instability diagnostic, not strong statistical confidence. The earlier default-policy reference sweep favored1×2 atG16 (518.28 versus514.40tok/s median); it is kept separate because the sweeps are temporally separated and their cost-model versions differ.

## Cost-model findings

The CPU reproduction exactly matches all42 frozen candidate costs, and all8 original global-batch decisions. AtG16 the model predicts6598.660ms for1×2 and6707.730ms for2×2. Thus the current discrepancy is **not caused solely by the1% fewer-chips tie rule**:2×2 already has a higher raw predicted cost. Removing the tie rule does not fixG16 and changes lower-batch choices. A decode-only objective, aligned with the chart metric and excluding the first decode step, also keeps the same8 choices.

A CPU-only scan checked125 single-parameter settings:

- Collective launch cost `ALPHA`:0.5–1.5× baseline (21settings).
- Decode projection rate `TFLOPS_DECODE`:0.5–1.5× (21settings).
- Fixed decode operation cost `DECODE_OP_S`:0.5–1.5× (21settings).
- Prediction tie tolerance:0–2% (21settings).
- Hypothetical2D host residual:−1 to+1ms/token (41settings; negative values are sensitivity probes, not a physical calibration recommendation).

**None selects2×2 only atG16 while preserving the other7 measured DP decisions.** Changes large enough to flipG16 also flip smaller batches that currently favor1×2. This finite scan does not prove every possible model change is impossible. It does show that simple global recalibration or a tie-rule adjustment is not an isolated, evidence-backed fix.

## Recommendation

Do not add aG16/Qwen special case or force a cost discount just to reproduce a0.1884% sample-median difference. There is currently no reliable evidence that2×2 is the faster setup atG16. Keep the result reported as a near tie, with1×2 using two chips instead of four.

If exact fastest-mesh selection is required, first run a prespecified interleaved stability comparison of the two plans atG16, withG8/G32 controls and balanced run order. For example,6 additional repetitions ×2 plans ×3 batches =36 new runs, retaining prior results separately or pooling only after exact source/configuration equivalence checks. If a stable crossover appears, profile batch-dependent projection/SDPA/collective costs and calibrate those components; then validate all8 DP batches and the long-context suite. That hardware study has **not** been launched.

Artifacts: `summary.json`, `baseline_predictions.json`, `measurement_stability.json`, `parameter_sensitivity.json`, `decode_only_objective.json`, and executable CPU-only investigation scripts/logs. Frozen source and existing experiment files were not changed. No accelerator APIs were allowed, and no hardware tests or goals were created.
