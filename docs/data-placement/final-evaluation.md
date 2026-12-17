# Final evaluation checklist and evidence index

This document is the final-report checkpoint for the joint cross-chip and
intra-chip placement contribution. It intentionally distinguishes measured
evidence from capability claims, numerical exclusions, and infrastructure
blocks. The current analytical cost model is preserved as the baseline; no
calibration result is silently reused as held-out validation.

## Reproducible artifacts

- Build the compact machine-readable index:
  `python experiments/placement_throughput/build_final_evaluation.py --output
  docs/data-placement/results/final-evaluation.json`
- Plot the measured-study overview:
  `python experiments/placement_throughput/plot_final_evaluation.py
  docs/data-placement/results/final-evaluation.json --output
  docs/data-placement/figures/final-evaluation-performance.png`
- Regenerate the eight-way heatmaps from `results/eight-way-selection.json`
  and the 27-way heatmaps from the `measured_studies` rows in
  `results/twenty-seven-way-selection.json` with
  `experiments/placement_throughput/plot_selection_heatmaps.py`.
- The builder reads only `summary.json`, `manifest.json`, and compressed
  `admission.json.gz`; weights, tensor caches, and raw worker logs are not
  included.
- Aggregate completed-cell metrics are in
  `results/selection-regret-aggregate-20261207.{json,md}`.

## Checklist

| Deliverable | Current evidence | Status |
| --- | --- | --- |
| 27-way candidate enumeration | Host tests cover all 27 independent role tuples; joint registry exposes them | Complete in code |
| Capability coverage by model/mesh | Compact admission archives for Qwen2.5-1.5B 1x1, Llama3.2-1B 1x1, Phi-3.5-mini 1x1, and Llama3.1-8B 1x1 | Partial |
| Actual residency and eager/trace checks | Per-layer admission observations and traces in each archive | Complete for completed cells |
| Measured placement performance | Repeated eight-residency studies plus complete Qwen2.5-7B, Llama3.2-1B, Phi3.5-mini, Qwen2.5-1.5B, and Llama3.1-8B 1x1 27-way timing cells | Partial; multi-chip and Gemma 27-way timing remain |
| Auto-Shard vs automatic selection vs measured winner | Existing repeated-ranking summaries retain analytical predictions and regret | Partial |
| Predicted/measured ranking metrics | Spearman, top-1/top-3, regret, spread, variability in summaries | Partial; five complete single-chip 27-way cells |
| Independent numerical quality | Paired FP32-reference teacher-forced checks completed for Qwen2.5-1.5B and Qwen2.5-7B DRAM, L1-interleaved, and width-sharded L1 | Partial |
| Joint versus sequential optimization | Host joint-selector tests and prior fixed-mesh hardware evidence | Partial; broad matched study remains |
| Five paper models and representative meshes | Gemma 1x4/2x2 probes are blocked by fabric; Qwen7 1x1 is complete | Incomplete |

## What is established

The mapper now exposes the complete Cartesian product of DRAM-interleaved,
L1-interleaved, and shape-driven L1 core-sharded choices for residual,
attention, and MLP. The shape-driven policy derives a legal layout from local
shape/capacity constraints and remains separate from performance ranking.
Completed single-chip admissions demonstrate that all 27 basic combinations
can execute and preserve requested residency/layout and eager/trace behavior on
Qwen2.5-1.5B, Llama3.2-1B, and Phi-3.5-mini. These are capability results,
not claims that every candidate is numerically equivalent to DRAM.

Repeated eight-residency studies provide measured baseline comparisons and
retain the unchanged analytical predictions. The Gemma 1x4 study, for
example, measured a 2.40% improvement from its fastest candidate over all-DRAM
with a 2.45% candidate spread; the unchanged selector's Spearman correlation
was 0.602. Such small spreads must be reported rather than overstated as large
optimization wins.

## Selection-regret matrix checkpoint

The reproducible eight-way table is
`results/eight-way-selection.json`; the report figures are
`figures/eight-way-selector-regret.png` and
`figures/eight-way-baseline-speedup.png`. It currently contains eight complete
three-repetition cells:

| Model / mesh | Predicted winner | Measured winner | Regret | Speedup vs DRAM | Spearman |
| --- | --- | --- | ---: | ---: | ---: |
| Gemma 3 27B / 1x4 | `r_l1__a_dram__m_l1` | `r_l1__a_l1__m_l1` | 0.26% | 2.40% | 0.602 |
| Gemma 3 27B / 2x2 | `r_dram__a_dram__m_dram` | `r_l1__a_l1__m_l1` | 2.88% | 2.80% | 0.133 |
| Llama 3.1 8B / 1x1 | `r_l1__a_dram__m_l1` | `r_l1__a_dram__m_l1` | 0.00% | 2.66% | 0.545 |
| Llama 3.2 1B / 1x1 | `r_l1__a_dram__m_l1` | `r_l1__a_l1__m_l1` | 1.27% | 2.78% | 0.528 |
| Llama 3.2 1B / 1x4 | `r_l1__a_dram__m_l1` | `r_l1__a_l1__m_l1` | 0.85% | 0.26% | 0.552 |
| Phi 3.5 mini / 1x1 | `r_l1__a_dram__m_l1` | `r_l1__a_l1__m_l1` | 0.29% | 2.76% | 0.426 |
| Phi 3.5 mini / 1x4 | `r_l1__a_dram__m_l1` | `r_l1__a_l1__m_l1` | 0.75% | 3.84% | 0.258 |
| Qwen 2.5 7B / 1x1 | `r_l1__a_dram__m_l1` | `r_l1__a_l1__m_l1` | 0.60% | 3.40% | 0.462 |
| Qwen 2.5 7B / 1x4 | `r_l1__a_dram__m_l1` | `r_l1__a_dram__m_l1` | 0.00% | 2.91% | 0.630 |
| Qwen 2.5 7B / 2x2 | `r_dram__a_dram__m_dram` | `r_l1__a_l1__m_l1` | 2.41% | 2.35% | -0.096 |

The completed single-chip 27-way timing cells are:

| Model / mesh | Predicted winner | Measured winner | Regret | Speedup vs DRAM | Spearman | Top-1 / top-3 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Qwen 2.5 7B / 1x1 | `r_l1__a_dram__m_l1` | `r_l1__a_l1__m_l1` | 0.60% | 3.40% | 0.462 | 0 / 1 |
| Llama 3.2 1B / 1x1 | `r_l1__a_dram__m_l1` | `r_l1__a_dram__m_l1` | 0.00% | 3.94% | 0.530 | 1 / 1 |
| Phi 3.5 mini / 1x1 | `r_l1__a_dram__m_l1` | `r_l1__a_l1__m_l1` | 0.44% | 2.80% | 0.576 | 0 / 1 |
| Qwen 2.5 1.5B / 1x1 | `r_l1__a_dram__m_l1` | `r_auto__a_dram__m_l1` | 0.48% | 3.06% | 0.579 | 0 / 1 |
| Llama 3.1 8B / 1x1 | `r_l1__a_dram__m_l1` | `r_l1__a_dram__m_l1` | 0.00% | 2.66% | 0.545 | 1 / 1 |

This cell contains three repetitions at prompt lengths 128 and 2048 for all
27 basic candidates. Its fastest-to-slowest spread is 102.36% because the
shape-driven MLP candidates are substantially slower on this workload; the
random-eligible mean regret is 32.45%. Four experimental attention alternatives
were timed as execution-pass diagnostics but are excluded from the primary
27-way row. See `results/qwen7-1x1-27way-20261207.md` and the measured rows in
`results/twenty-seven-way-selection.json`.

This is not the full mesh matrix. Missing or incomplete requested cells include
Llama 3.1 2x2, Llama 3.2 2x2, Phi 2x2, and 27-way timing for all models. The
27-way machine-readable table is `results/twenty-seven-way-selection.json`;
it retains both capability-admission rows and measured ranking rows; unmeasured
ranking fields remain absent rather than inferred.

## Known limitations and honest negative results

## Qwen2.5-1.5B joint-search follow-up

The post-reset ordinary Qwen2.5-1.5B 1x4 baseline passed record, eager, and
trace checks at prompt lengths 128 and 2048. The expanded 27-way admission
then reached five candidates before a repeated e4-0 Ethernet heartbeat failure;
its partial evidence is recorded in
`results/qwen15-1x4-27way-fabric-block-20261207.md` and is not included in
ranking aggregates. A minimal 1x2 mesh open/close passed, but the first
ordinary 1x2 decode hit the recurring e1-6 heartbeat failure before model
construction; see `results/qwen15-1x2-baseline-fabric-block-20261207.md`.
The host selector nevertheless enumerates all four mesh plans and all 26
non-baseline local tuples for Qwen2.5-1.5B, including unrestricted AUTO
selection; the regression coverage is in
`test_joint_selection.py::test_qwen15_joint_plan_space_keeps_all_local_roles_on_each_mesh`.

- Most 27-way candidates have not yet received repeated performance runs;
  admission and performance are separate stages.
- DRAM-relative PCC/NRMSE discrepancies are recorded as execution passes until
  independent higher-precision/reference and model-quality checks resolve them.
- Some 1x4/2x2 studies are blocked by intermittent fabric/topology failures;
  these are infrastructure blockers, not placement exclusions.
- Gemma 3 27B probes using both the corrected `N300x1x4` (1x4) alias and the
  `N150x4` (2x2) alias failed before model construction with the same stock
  runtime error: `Expected 6 eth links from physical chip 1 to physical chip
  2`. The failed probe states and preflight evidence remain under
  `block_hardware_results/gemma3-1x4-27way-20261207-v2/` and
  `block_hardware_results/gemma3-1x4-27way-20261207/`.
  A fresh v3 retry after a passing standalone preflight reproduced the same
  control-plane error; its compact manifest and failed state are under
  `block_hardware_results/gemma3-1x4-27way-20261207-v3/`.
  The compact diagnosis is also recorded in
  [`results/gemma3-27b-27way-fabric-block-20261207.md`](results/gemma3-27b-27way-fabric-block-20261207.md).
- The width-sharded S path now uses an analytical grid/program cost selector
  based on matrix work, DRAM/L1 traffic, multicast and layout redistribution.
  Its initial eligible performance evidence is residual-only on two single-chip
  models; see `s-width-analytical-cost-model.md`. Qwen2.5-1.5B MLP and attention
  S runs remain excluded from ranking comparisons because they fail the
  unchanged strict numerical gate.
- Prefill, larger batches, DP>1, and all cross-chip weight placements remain
  outside the validated decode scope unless explicitly listed in a study.

## Current execution checkpoint

The Qwen2.5-7B and Llama3.1-8B N150 1x1 27-way admission and timing
collections are complete.
The per-run evidence remains under
`experiments/placement_throughput/block_hardware_results/qwen7-1x1-27way-20261207/`;
the compact admission archive and summary are the report artifacts. Analytical
predictions were retained unchanged; no fit or calibration was performed.

For the S selector follow-up, the current Qwen2.5-1.5B attention-S plan was
also executed on all 28 layers using its selected 4×4 output-projection
program. Placement and eager/trace replay passed, but the strict numerical
comparator gate failed (minimum PCC 0.98459, maximum NRMSE 0.17643); this
candidate is excluded from eligible performance comparisons. See
[`s-width-analytical-cost-model.md`](s-width-analytical-cost-model.md) and its
compact [admission record](results/s-selected-attention-admission-20261208.json).
# Unified 27-way single-chip evaluation: current partial checkpoint

Predictions are frozen in `results/unified-27way-single-chip-predictions-20261208.json` (SHA256 `7947b0c8f57a1eb07ed733c345dd422670fd1948df988e1df8d3fa4304079ee1`). The current performance-only join is `results/unified-27way-single-chip-evaluation-20261208.json` (SHA256 `9fd447eeda3be0d86e99b0334f2bbd8a65253dc3da6cfe2c0da6513e75ecf8df`). This is still a partial retrospective replay: no model/workload cell yet has all 27 policies measured with exact matching execution mappings. Its aggregate regret and rank statistics must not be presented as the final 27-way evaluation.

Both Dec 8 frozen prediction manifests retain `1d3c8a8` as the Git base commit at freeze time. The working tree contained the analytical corrections then; the per-file source hashes were frozen and match the corrected files committed in `9dae896`, as well as the current production-source hashes. Treat those hashes—not the base-commit field alone—as the source identity. The manifests themselves remain unchanged.

The evaluator admits a timing row based on successful execution, eager/trace and placement checks, exact current S grid/program observation, matching runtime identity, and at least three timing samples. DRAM-relative strict numerical status is retained in each row but does not gate performance-only evaluation.

| Model | Prompt | Eligible / 27 | Predicted best | Measured best | Regret | Speedup vs DDD | Spearman |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| Qwen2.5-1.5B | 128 | 13 | `r_l1__a_l1__m_l1` | `r_l1__a_dram__m_l1` | 2.66% | 5.99% | 0.632 |
| Qwen2.5-1.5B | 2048 | 13 | `r_l1__a_l1__m_l1` | `r_auto__a_auto__m_l1` | 0.67% | 2.20% | 0.687 |
| Llama-3.2-1B | 128 | 12 | `r_l1__a_l1__m_l1` | `r_l1__a_l1__m_l1` | 0.00% | 4.58% | 0.392 |
| Llama-3.2-1B | 2048 | 12 | `r_l1__a_l1__m_l1` | `r_l1__a_dram__m_l1` | 1.39% | 2.45% | 0.615 |
| Phi-3.5-mini-instruct | 128 | 8 | `r_l1__a_l1__m_l1` | `r_l1__a_l1__m_l1` | 0.00% | 2.87% | 0.905 |
| Phi-3.5-mini-instruct | 2048 | 8 | `r_l1__a_l1__m_l1` | `r_l1__a_l1__m_l1` | 0.00% | 3.08% | 0.929 |
| Llama-3.1-8B | 128 | 12 | `r_l1__a_l1__m_l1` | `r_auto__a_l1__m_l1` | 0.20% | 2.48% | 0.755 |
| Llama-3.1-8B | 2048 | 12 | `r_l1__a_l1__m_l1` | `r_l1__a_dram__m_l1` | 0.35% | 2.76% | 0.818 |
| Qwen2.5-7B | 128 | 8 | `r_l1__a_l1__m_l1` | `r_l1__a_l1__m_l1` | 0.00% | 3.96% | 0.762 |
| Qwen2.5-7B | 2048 | 8 | `r_l1__a_l1__m_l1` | `r_l1__a_dram__m_l1` | 0.37% | 2.34% | 0.810 |

Across these incomplete eligible subsets, mean regret is 0.56% and mean Spearman is 0.730. This is diagnostic only: changing candidate coverage can change each measured winner, regret, and correlation. In particular, eight measured choices are available for Phi and Qwen2.5-7B while thirteen are available for Qwen2.5-1.5B. The machine-readable JSON retains all 27 predictions and per-candidate timing, numerical status, mapping checks, and reasons for ineligibility.

The resumed Qwen2.5-1.5B current-S study completed its queued cells with zero failures. The all-S policy `r_auto__a_auto__m_auto` had median TPOT 25.621 ms (P=128) and 26.355 ms (P=2048), with strict numerical admission false; these rows remain included in the performance-only analysis because execution, actual mapping, and three-run cohorts passed. No 33.9 ms same-policy comparison has been verified, so no paired speedup claim is made from that older figure.

## Corrected multi-mesh joint replay checkpoint

`results/unified-dis-evaluation-corrected-20261208.{json,md}` replays the preserved corrected unfitted prediction manifest against the existing multi-mesh timing archives. Its source hashes for `local_analytical.py`, `width_shard_cost.py`, and `joint_selection.py` match the current checkout. The report now records measured-space coverage explicitly.

The model predicts 1,872 complete plans across the six model families and evaluated mesh/weight contexts, while the archived measured set contains 113 complete D/I plans across 15 mesh/weight cells (14–27 plans per model). Only eight D/I local policies are timed per measured cell; the multi-mesh archive contains **zero S (shape-sharded L1) timing rows**. Therefore the measured oracle and the following regret are for the available D/I subset, not an exhaustive D/I/S joint optimum. Per-plan numerical admission was not cross-joined to these repeat-timing archives, so this is a performance-only comparison and does not establish numerical eligibility. No cost-model parameters were refit.

The archived multi-mesh repeat manifests do not record a prompt path or prompt-content hash. An inspected Qwen2.5-1.5B 1x4 run log confirms prompt length 128, 200 requested decode steps, and the 1024-token sequence limit, but exact prompt-token identity cannot be audited across all archived cells. Treat the current multi-mesh aggregate as matched on recorded workload dimensions/configuration, not as a strict paired-input comparison. The repeat runner now records a prompt SHA256 and rejects resume into an output directory whose workload/source identity differs; future paired S follow-ups should record and reuse the exact same prompt file for all compared policies.

| Strategy | Mean regret vs measured D/I oracle | Mean speedup vs original | Mean TPOT |
| --- | ---: | ---: | ---: |
| Original AutoShard, DDD | 14.57% | 0.00% | 34.062 ms |
| Sequential: original cross-chip plan, then local selection | 11.57% | 2.63% | 33.223 ms |
| Unified unfitted joint selection | 3.12% | 8.08% | 30.869 ms |
| Fastest measured D/I plan in the archived subset | 0.00% | 10.88% | 30.393 ms |

Joint selection changes the inter-chip plan versus sequential selection for one of six models: Llama 3.1-8B moves from 1x1 (42.05 ms) to 1x4 (27.93 ms). The other five models retain the same measured complete plan. Averaged over the six models, the joint selection is 5.60% faster than the sequential selection. This supports a measured benefit in the available restricted space, while leaving multi-mesh S and broader TP/DP/weight-partition coverage unfinished.

Figure [`unified-joint-di-subset-20261208.pdf`](figures/unified-joint-di-subset-20261208.pdf) summarizes the per-model latency reduction and selected plan for this measured D/I subset. Its oracle is explicitly limited to the measured plans shown in the coverage counts.

| Model | Original DDD | Sequential plan | Joint plan | Joint regret vs measured subset | Best measured D/I |
| --- | ---: | --- | --- | ---: | ---: |
| Qwen2.5-1.5B | 17.34 ms | 1×1 / III, 17.01 ms | 1×1 / III, 17.01 ms | 9.46% | 1×2 / IDI, 15.54 ms |
| Qwen2.5-7B | 24.43 ms | 1×4 / IDI, 23.72 ms | 1×4 / IDI, 23.72 ms | 0.00% | 1×4 / IDI, 23.72 ms |
| Llama-3.2-1B | 13.06 ms | 1×1 / III, 12.66 ms | 1×1 / III, 12.66 ms | 7.98% | 1×4 / III, 11.72 ms |
| Phi-3.5-mini-instruct | 20.81 ms | 1×4 / IDI, 20.16 ms | 1×4 / IDI, 20.16 ms | 0.75% | 1×4 / III, 20.01 ms |
| Llama-3.1-8B | 43.16 ms | 1×1 / III, 42.05 ms | 1×4 / IDI, 27.93 ms | 0.29% | 1×4 / III, 27.85 ms |
| Gemma-3-27B | 85.57 ms | 1×4 / IDI, 83.74 ms | 1×4 / IDI, 83.74 ms | 0.26% | 1×4 / III, 83.52 ms |

The arithmetic mean of per-model joint-regret values is 3.12%; it masks misses above 5% for Qwen2.5-1.5B and Llama-3.2-1B. The table therefore reports per-model regret rather than implying the target is uniformly met.

The 3.12% aggregate joint regret is below 5%, but the per-model target is not met for every model: regret is 9.46% for Qwen2.5-1.5B and 7.98% for Llama-3.2-1B in this restricted measured set. This unresolved result must remain visible in the final evaluation.

### Current 1x1 S supplement (Qwen2.5-1.5B only)

The source-matched supplement in [`unified-dis-evaluation-s1x1-augmented-preview-20261208.json`](results/unified-dis-evaluation-s1x1-augmented-preview-20261208.json) adds five currently observed S policies to Qwen2.5-1.5B at 1x1 with no cross-chip weight split. It does not add multi-mesh S measurements or change the six-model D/I table above. Each listed timing is the median of six samples: three at prompt length 128 and three at 2048. Every policy passed execution, exact mapping, runtime identity, and timing checks; strict numerical admission is recorded independently.

| Local policy | Median TPOT | Strict numerical admission |
| --- | ---: | --- |
| `r_auto__a_auto__m_auto` (SSS) | 26.074 ms | fail at both prompts |
| `r_auto__a_auto__m_dram` (SSD) | 17.294 ms | fail at both prompts |
| `r_auto__a_auto__m_l1` (SSI) | 17.142 ms | fail at both prompts |
| `r_auto__a_dram__m_auto` (SDS) | 26.306 ms | fail at both prompts |
| `r_auto__a_dram__m_dram` (SDD) | 17.318 ms | pass at both prompts |

Adding these rows changes neither the Qwen2.5-1.5B unified joint selection nor the measured subset oracle: the selector remains at 1x1/III (17.01 ms), while the fastest measured complete plan remains 1x2/IDI (15.54 ms). Figure [`unified-joint-di-plus-current-s1x1-preview-20261208.pdf`](figures/unified-joint-di-plus-current-s1x1-preview-20261208.pdf) visualizes the six-model D/I comparison plus this Qwen-only S supplement. The active finalizer will produce a separate full-queue augmented join; the final report will be updated from that complete result.

## S core-grid/program validation status

The earlier Qwen2.5-1.5B single-chip grid sweeps are retained as historical diagnostics in `results/qwen15-1x1-width-sharded-core-study-20261207.md` and `results/qwen15-1x1-residual-analytical-grid-measurements-20261208.json`. They show useful candidate spreads and small sampled regrets, but their recorded runner/source hashes do not match the current runtime observer and corrected cost sources; fallback/program use was not fully observed in those runs. Do not treat those timings as exact source-matched validation of the current S selector. The active five-model 27-way queue will verify selected S mappings and collect complete-policy latency; alternative-grid sweeps with current program/fallback observations remain required to establish Task 1.
