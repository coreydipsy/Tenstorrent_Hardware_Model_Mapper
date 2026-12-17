# Evaluation results

[November 10 integration and validation](HANDOFF_20261110.md).

[Consolidated source and snapshot handoff](HANDOFF.md): included artifacts,
validation, and machine-specific reproduction requirements.

[Progress, retries, checks, and data organization](TEST_RUN_TRACKING.md) ·
[Audited run snapshot](tracking/RUN_SNAPSHOT_20261028.md)

| Evaluation | Protocol / results | Live status |
|---|---|---|
| Gemma-3-27B repaired six-selector heuristic comparison (126 fresh runs) | [Protocol](gemma_heuristics_20261110/README.md), [comparison](gemma_heuristics_20261110/COMPARISON.md) | [Status](gemma_heuristics_20261110/generated/status.json) |
| Model-weighted workload heuristic (four models; 105 fresh runs; fixed dense parameter-token budget) | [Protocol](model_workload_20261109/README.md), [comparison](model_workload_20261109/COMPARISON.md) | [Status](model_workload_20261109/generated/status.json) |
| Workload-size heuristic (four models; 105 fresh runs; fixed token thresholds) | [Protocol](workload_size_20261105/README.md), [comparison](workload_size_20261105/COMPARISON.md) | [Status](workload_size_20261105/generated/status.json) |
| Llama 3.2 1B DP sweep (host sampling, 126 fresh runs) | [Protocol](llama1b_dp_20261104/README.md), [results](llama1b_dp_20261104/RESULTS.md) | [Status](llama1b_dp_20261104/generated/status.json) |
| Max-TP rerun, prefer feasible 1x4 over 2x2 | [Protocol](max_tp_1x4_20261102/README.md), [before/after comparison](max_tp_1x4_20261102/COMPARISON.md); 84 host-sampling + 21 Qwen default-sampling fresh runs | [Status](max_tp_1x4_20261102/generated/status.json) |
| Data parallelism | [DP results](DP_RESULTS.md), [protocol](DP_EXPERIMENTS.md) | [Auto sweep](global_batch_auto_20261023/status.json), [reference sweep](global_batch_reference_20261023/status.json) |
| Initial fixed-global-batch DP | [Results](global_batch_20261022/results.csv) | [Status](global_batch_20261022/status.json) |
| Qwen DP, original default-sampling sweep | [Protocol](qwen_default_sampling_20261026/README.md) | [Status](qwen_default_sampling_20261026/status.json) |
| Qwen revised-ranking DP, default sampling | [Protocol](qwen_sampling_ranking_20261026/README.md) | [DP status](qwen_sampling_ranking_20261026/generated/dp/status.json), [validation](qwen_sampling_ranking_20261026/generated/dp/validation.json) |
| Qwen revised-ranking long-context, default sampling | [Protocol](qwen_sampling_ranking_20261026/README.md) | [Long-context status](qwen_sampling_ranking_20261026/generated/long_context/status.json), [queue status](qwen_sampling_ranking_20261026/generated/status.json) |
| Long context, Auto-Shard / forced meshes | [Protocol](/tmp/tt-metal-long-context-runs/experiments/no_dp_workloads/README.md), [results](/tmp/tt-metal-long-context-runs/experiments/no_dp_workloads/generated/results.csv) | [Status](/tmp/tt-metal-long-context-runs/experiments/no_dp_workloads/generated/status.json) |
| Memory-first heuristic / Auto-Shard | [Protocol](memory_first_20261025/README.md), [comparison](memory_first_20261025/COMPARISON.md) | [Status](memory_first_20261025/generated/status.json) |
| Max-TP heuristic / Auto-Shard (four models) | [Protocol](max_tp_20261026/README.md), [comparison](max_tp_20261026/COMPARISON.md) | [Three-model status](max_tp_20261026/generated/status.json), [Llama 3.2 1B](max_tp_20261026/llama1b/generated/status.json) |
| Qwen phase-calibrated Auto-Shard, default sampling | [Protocol](qwen_phase_calibrated_20261028/README.md) | [Queue status](qwen_phase_calibrated_20261028/generated/status.json), [run status](qwen_phase_calibrated_20261028/generated/long_context/status.json) |
| Heuristic follow-ups: Llama 1B memory-first; Qwen default sampling, both heuristics | [Protocol](heuristic_followups_20261028/README.md), [results](heuristic_followups_20261028/RESULTS.md) | [Status](heuristic_followups_20261028/generated/status.json) |
| Gemma-3-27B heuristic / Auto-Shard | [Protocol](gemma_memory_first_20261026/README.md), [comparison](gemma_memory_first_20261026/COMPARISON.md) | [Status](gemma_memory_first_20261026/generated/status.json) |
| Gemma-3-27B long-context | [Protocol](gemma_followups_20261026/README.md) | [Status](gemma_followups_20261026/long_context/status.json) |
| Gemma-3-27B global-batch / DP | [Protocol](gemma_followups_20261026/README.md) | [Status](gemma_followups_20261026/dp/status.json) |

Latest organization review: 2026-10-28. The revised Qwen DP and long-context
suites are complete with 126/126 and 105/105 successes. Both max-TP groups
are complete (126/126 including 63 reused baselines, and 42/42 fresh).
Qwen phase calibration is now running a separate 105-run validation; consult
its live status below. The heuristic follow-up runner is being prepared;
absence of a live status/controller is not a queued run.

Gemma long-context and global-batch / DP remain paused at the user's request.
Older fixed-global, AUTO DP, and Gemma heuristic results include explicit failures
or coverage gaps; see the audited snapshot rather than interpreting “complete”
as all-successful. Status links are authoritative; this paragraph is a snapshot.
Compare within matched suites, not across raw tables.

| New evaluation / retained evidence | Protocol / data | Live status |
|---|---|---|
| Qwen phase-calibrated long context | [Protocol](qwen_phase_calibrated_20261028/README.md), [results](qwen_phase_calibrated_20261028/generated/long_context/results.csv) | [Run status](qwen_phase_calibrated_20261028/generated/long_context/status.json), [controller](qwen_phase_calibrated_20261028/generated/status.json) |
| Llama 1B memory-first / Qwen default-sampling heuristic follow-ups | [Runner](heuristic_followups_20261028/run.py); prepared artifacts appear under `generated/` | Discover `generated/status.json` when created; no live status at review |
| Original long-context retained copy | [Archive](long_context_archive_20261028/), [SHA-256 provenance](long_context_archive_20261028/ARCHIVE_PROVENANCE.json) | Completed snapshot; original live path above remains authoritative |

For each progress review, discover new `status.json` files throughout `experiments/`
and check external live suites linked above before summarizing. Include all suite
groups, distinguish reused baselines from fresh runs, and distinguish prepared
work from a live queue. Retry/repair logs and figure-data snapshots belong to their
parent suite and must not be counted as additional independent suites.
