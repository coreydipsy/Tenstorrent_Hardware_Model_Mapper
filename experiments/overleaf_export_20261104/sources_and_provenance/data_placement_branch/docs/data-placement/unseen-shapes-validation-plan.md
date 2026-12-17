# Frozen v2: additional unseen-shape study

## Purpose and scope

Test the existing v2 local MLP estimator on geometry pairs never previously used
in fitting or evaluation. Keep coefficients, kernels, candidate programs,
numerical gates, defaults and model-specific automatic-selection domains unchanged.
This is synthetic component validation, not a full-model throughput study.

## Predeclared probes

| Input width | Hidden width | Purpose |
| ---: | ---: | --- |
| 512 | 2048 | Small-shape extrapolation below the previous 768-wide minimum |
| 1280 | 5120 | Previously unused input width |
| 1792 | 7168 | Previously unused input width |
| 2048 | 8192 | New pair at a familiar input width |
| 2560 | 10240 | New pair at a familiar input width |
| 3072 | 10240 | New intermediate/input ratio |
| 3840 | 15360 | Previously unused input width |
| 4096 | 18432 | Large pair within previously observed dimension ranges |

Before measurement, verify pairwise disjointness against all nine development
pairs and all six previous fresh evaluation pairs. Freeze those source hashes,
the plan, runner, collector, candidate registry and both model profiles in a
manifest. Record feasibility per candidate, including coverage of 2/4/8-core
programs. A small-case stress failure still fails the overall gate; also report
in-range results separately so the extrapolation limitation is clear.

## Collection and gates

Reuse the production collector: single Wormhole chip, reference batch-1 decode,
BF16 input, BF4/BF4/BF8 weights, two deterministic input seeds, and median of five
blocks of 50 warmed trace executions per candidate/input. Use the same synthetic
weight generation and existing geometry/L1-capacity filters. The checkpoint
supplies precision/model configuration; weights for this study are synthetic.

Require PCC >= 0.999, NRMSE <= 0.05, CPU-reference NRMSE increase <= 0.01 and
exact trace/eager equality on both inputs before admitting a candidate for a
shape. Exclude failures from timing comparison and report all rejections. Every
shape must retain DRAM and L1 baselines for study completeness.

Compare frozen predictions to the median of the two seed latencies. Overall
acceptance requires worst candidate error <= 20% and selected measured latency
<= 1.01 times the fastest admitted candidate for every shape. Report strict
winner matches, per-seed selection regret, and a separate seven-shape in-range
summary. Do not drop shapes, change thresholds, refit or expand runtime scope.

## Plan verification and implementation checks

- Inspect the collector to confirm it uses the actual production MLP and candidate
  policies; its existing synthetic shape-list hook avoids changing measured code.
- Check new pairs against recorded measurement data, rather than names alone.
- Use the existing shared lock and device ownership checks. No reset is needed.
- Hash checks before collection and evaluation must reject changed profiles or
  execution sources. Verify complete shape/candidate/seed coverage and recompute
  medians from recorded timing samples before evaluating the estimator.
- Implement evaluation helpers with CPU tests for overlap rejection, incomplete
  data and numerical candidate exclusion. Verify formulas and gates again from
  the saved final evidence, independently of the collection process.
- If gates pass, the next proposed step is another full-model transfer study.
  If gates fail, preserve evidence and diagnose the failing shapes before any
  separately planned refit. Neither outcome silently promotes broader support.

The preceding second-model work is committed locally as `dbc80e0934`. New study
work stays uncommitted. Nothing is pushed.
