# Auto-shard handoff — 2026-10-28

This commit consolidates the recent DP, long-context, memory-first, max-TP,
Gemma preparation, and experiment-tracking work on top of `149d2095a4`.
The older `desc-layer`, `eth-link-selection`, and `working_branch` branches
are deliberately excluded. The other older branches were already ancestors
of that base. Original working checkouts and benchmark execution copies were
left intact.

## Implementation

The normal model source now combines:

- Actual tokenized workloads, context-sensitive costs and memory sizing, and
  per-replica workload propagation from `long-context-runs`.
- Revised DP ranking, shared runtime/host MLP padding, parent-fabric bandwidth
  estimates, host replica overhead, and the documented 1% ranking tie policy.
- `AUTO_SHARD_OBJECTIVE=analytical` (default), `memory_first`, and `max_tp`.
  Both heuristics retain their uncalibrated communication objective for legacy
  and context workloads. Placement caches distinguish all three objectives.
- Gemma chunk-limit discovery that preserves subclass identity and `super()`.
- Guarded device recovery, bounded runner retries, workload/result acceptance
  checks, comparison reports, and run tracking.

This combined source is a new integration version. Historical timings belong
to their original frozen sources, not automatically to this version. The
separate phase-calibrated Qwen implementation is retained in its experiment's
`cost-model.patch` and `generated/sources.tar.gz`; it is not enabled in the
default model source. Its copied controller status still says `running` and
there is no final validation record in this snapshot.

## Results and reproducibility

Start with [the experiment index](EXPERIMENT_INDEX.md),
[DP results](DP_RESULTS.md), and [the tracking guide](TEST_RUN_TRACKING.md).
The original no-DP workload implementation is now available at
[`no_dp_workloads/`](no_dp_workloads/).

The commit includes available result tables, result journals, prepared
manifests/prompts, status snapshots, source patches/archives, reports, and
figure/deck artifacts, including selected files normally hidden by broad
Git ignore patterns. Runtime logs, tensor caches, bytecode, and queue locks
are not included. Original copies remain on the experiment machine.

Copied status files and dated reports are historical evidence, not a live
queue after cloning. Some reports may predate the copied tables. Raw-log links
and archive manifests describe the original full local evidence collection;
they may refer to omitted logs. The original archive manifest is preserved
without rewriting its hashes. `HANDOFF_FILES.json` records the SHA-256 hashes
and sizes of the experiment artifacts actually included in this commit.

The experiment runners and frozen manifests retain original absolute paths
such as `/home/abhi/tt-metal`, `/tmp/tt-metal-*`, and the Metalium Python
environment. Some runner tests also use those recorded local fixtures.
These are machine-specific research scripts, not a portable queue launcher.
On another machine, configure the runtime/checkpoints, restore the intended
frozen sources, and prepare a new manifest with local paths before running
hardware experiments. Keep historical manifests and measurements unchanged.
Use the regular demo entry point for new runs of the consolidated source.

## Validation

The host cost-model/workload suite and experiment-runner suite pass using
the existing Metalium Python environment and compiled runtime. Hardware
experiments were not started, resumed, reset, or rerun for this integration.
The cost-model suite guards against accelerator access. Runner checks include
local historical fixtures and are not a claim of clean-machine portability.

From a configured checkout:

```bash
python -m pytest models/tt_transformers/tt/auto_shard/tests \
  models/tt_transformers/tt/auto_shard/cost_model/tests \
  -o addopts='--import-mode=importlib -q'
python -m pytest experiments/tests \
  experiments/qwen_sampling_ranking_20261026/test_run.py \
  experiments/gemma_followups_20261026/test_runner.py \
  -o addopts='--import-mode=importlib -q'
```
