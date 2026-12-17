# Test runs: progress, retries, checks, and results

This is the operating record for the queued DP, long-context, and heuristic
experiments. Commands run from `/home/abhi/tt-metal`. Last organization review:
2026-10-28. Live status files supersede every dated snapshot below.

## Where to start

- Gemma heuristic repairs and fresh comparison (2026-11-10):
  [protocol](gemma_heuristics_20261110/README.md),
  [status](gemma_heuristics_20261110/generated/status.json),
  [comparison](gemma_heuristics_20261110/COMPARISON.md).
  126 fresh runs: all six selectors, seven workloads, three repetitions.
  Shared joint-memory feasibility and full prefill up to16K; full suite waits
  for diagnostic success. Session `gemma-heuristics-20261110`. Existing guarded
  reset/retry/resume rules. Old paused Gemma DP/forced-mesh queues stay paused.

- Model-weighted workload heuristic (2026-11-09): [protocol](model_workload_20261109/README.md),
  [status](model_workload_20261109/generated/status.json),
  [comparison](model_workload_20261109/COMPARISON.md). 105 fresh runs; fixed dense
  parameter-token budget selects 1x1/1x2/1x4. Session `model-workload-20261109`;
  existing shared lock, guarded reset, heartbeat, retry and resume checks.
  Resume with `python experiments/model_workload_20261109/run.py --queue`;
  add `--retry-failed` only after diagnosis. Plot uploads wait for this sweep.

- Workload-size heuristic (2026-11-05): [protocol](workload_size_20261105/README.md),
  [status](workload_size_20261105/generated/status.json),
  [comparison](workload_size_20261105/COMPARISON.md). 105 fresh runs across four
  models (84 host plus 21 Qwen default); fixed B×S thresholds 1024/4096 select
  1x1/1x2/1x4. Session `workload-size-20261105`; guarded recovery and shared lock.
  Resume using `python experiments/workload_size_20261105/run.py --queue`;
  add `--retry-failed` only after diagnosing failures. Historical AUTO is separate.

- Llama 1B DP sweep (2026-11-04): [protocol](llama1b_dp_20261104/README.md),
  [status](llama1b_dp_20261104/generated/status.json), [results](llama1b_dp_20261104/RESULTS.md).
  126 fresh runs, forced host sampling, all supported plans at global batches
  1–128. Session `llama1b-dp-20261104`; existing guarded recovery and shared lock.
  Resume with `python experiments/llama1b_dp_20261104/run.py --queue`; use
  `--retry-failed` only after diagnosing failures.

- Max-TP 1x4 rerun (2026-11-02): [protocol](max_tp_1x4_20261102/README.md),
  [status](max_tp_1x4_20261102/generated/status.json),
  [comparison](max_tp_1x4_20261102/COMPARISON.md). 105 fresh heuristic runs;
  session `max-tp-1x4-20261102`. Uses the shared lock and waits for device owners
  before resetting. Resume with `python experiments/max_tp_1x4_20261102/run.py --queue`;
  add `--retry-failed` only after diagnosis. Old max-TP evidence remains separate.

- [Experiment index](EXPERIMENT_INDEX.md): protocols, comparisons, and live status.
- [Audited run snapshot](tracking/RUN_SNAPSHOT_20261028.md): all 15 current groups,
  successes, failures, deferrals, reuse, and canonical data locations.
- [Machine-readable audit](tracking/audit_20261028.json): counts and integrity findings.
- [Read-only audit script](tracking/audit_runs.py): repeat the organization checks.
- [DP result guide](DP_RESULTS.md) and [historical recovery record](DP_RECOVERY_20261024.md).

## Progress checks

```bash
# Include ignored generated files; ordinary rg --files misses many live outputs.
rg --files --hidden --no-ignore experiments -g status.json -g progress.json
rg --files --hidden --no-ignore /tmp/tt-metal-long-context-runs/experiments/no_dp_workloads -g status.json

# Cross-check canonical rows, journals, raw-log links, and successful metrics.
python experiments/tracking/audit_runs.py

# Current hardware run and its controller are separate status files.
cat experiments/qwen_phase_calibrated_20261028/generated/status.json
cat experiments/qwen_phase_calibrated_20261028/generated/long_context/status.json
tail -n 40 experiments/qwen_phase_calibrated_20261028/generated/queue.log

# Inspect sessions without starting/stopping a test.
tmux list-panes -a -F '#{session_name}:#{window_index}.#{pane_index} pid=#{pane_pid} command=#{pane_current_command} dead=#{pane_dead}'
tmux capture-pane -p -t qwen-phase-20261028 -S -60
```

For each review, discover new suites first, including new manifests without status
files. Review `other_status_files` and `new_manifest_directories_to_review` in the
audit output. Add new canonical groups to `SUITES` in the audit script and to the
index. Retry archives, controller statuses, diagnostics, and figure-data copies
are not additional independent experiments. The script lists these for review;
it does not automatically classify every new directory.

A surviving tmux session is not evidence of a running queue: completed sessions
often contain an idle shell. Match the controller PID, current run/attempt,
latest log growth, and canonical result count. Run host process/device checks
outside the process-isolated sandbox when needed:

```bash
ps -eo pid,ppid,etime,args | rg 'experiments/|pytest|tt-smi'
fuser /dev/tenstorrent/0 /dev/tenstorrent/1
```

`fuser` exit 1 with no output means idle to the recovery helper; any other result
or diagnostic output is not a clean idle check. A quiet log alone does not prove
a hang: use elapsed time, the configured watchdog, and the runner's recovery state.

Report successful/target, failed, deferred, unattempted, reused, current ID,
attempt, and reason for a wait/halt. `complete` can mean all entries were processed:
the initial fixed-global suite is complete with 53 successes and one failure.
`complete_with_gaps` is not complete successful coverage. `paused` remains paused;
in particular, Gemma follow-ups require an explicit request to resume.

## Retry and recovery procedure

1. Identify the failed run ID and inspect its raw attempt, heartbeat, reset, and
   controller logs. Keep its manifest, workload, sampling policy, and source hash
   provenance intact. Do not diagnose from the final timing line alone.
2. Confirm no existing controller owns the suite. Keep queue locks and the shared
   `/tmp/tt-metal-hardware-experiments.lock`; do not bypass them. A predecessor
   that halted, is unreadable, or is paused is not successful completion.
3. Check frozen sources before resuming. Archive a deliberate repair and its
   previous results/hashes separately; do not silently re-freeze a changed
   implementation into an active experiment.
4. Resume through that suite's runner. Successful IDs are retained. A normal
   resume may skip all previously attempted IDs; use the supported failed-retry
   option only when retrying failures intentionally. Never delete CSV rows or
   journals to force a retry.
5. Preserve every attempt and reset log. Canonical tables use the latest outcome
   per run ID; append-only histories may contain multiple outcomes. Count each
   repetition once. Instrumented diagnostics are excluded from benchmark medians.
6. Recheck coverage, canonical/journal agreement, raw-log links, and comparison
   gates. Refresh only the exports/figures for the affected suite.

The established newer runners allow three attempts per case, 30-minute process
and pytest timeouts, and guarded recovery. They check device users, fresh Ethernet
heartbeats, and suite-local tensor caches. UMD reset falls back to Luwen only
after another idle check; reset commands have their own timeout. Failed/refused
recovery or two consecutively exhausted hardware cases stops the newer queues.
Pytest setup errors stop without hardware retry. The newer recovery backend also
cleans up after the final failed attempt before releasing the hardware lock.
Earlier DP runners have stricter stop behavior; use each runner's implementation
and protocol rather than assuming all versions share the latest behavior.

The special original Qwen batch-64 retry has a **five-minute** attempt timeout,
TERM then KILL after 30 seconds, three attempts, and final cleanup. Its latest
record is halted after three failures with cleanup successful, not a successful
benchmark. See [retry status](global_batch_auto_20261023/logs/qwen64_retry_20261026/status.json).
This is separate from the revised Qwen batch-32 retry, which subsequently passed.

These are resume commands for use **after diagnosis and only when that queue is
not already running**; documenting them does not start a queue:

```bash
# Qwen phase calibration / revised ranking: failed retries are built into --queue.
/home/abhi/miniforge3/envs/metalium/bin/python experiments/qwen_phase_calibrated_20261028/run.py --queue
/home/abhi/miniforge3/envs/metalium/bin/python experiments/qwen_sampling_ranking_20261026/run.py --queue

# Heuristic runners expose an explicit failed-retry option.
/home/abhi/miniforge3/envs/metalium/bin/python experiments/memory_first_20261025/run.py --queue --retry-failed
/home/abhi/miniforge3/envs/metalium/bin/python experiments/max_tp_20261026/run.py --queue --retry-failed
/home/abhi/miniforge3/envs/metalium/bin/python experiments/max_tp_20261026/run.py --group llama1b --queue --retry-failed
```

Gemma's specialized `resume.py` classifies confirmed OOM/unsupported-operation
failures and defers identical later repetitions, retaining explicit coverage gaps.
See its [protocol](gemma_memory_first_20261026/README.md). Do not apply this
classification to unrelated failures or automatically resume the paused follow-ups.

## Validation checks

Before hardware execution, use the relevant runner's `--dry-run` to verify the
frozen manifest and sources. This is a host-only validation, not a hardware pass:

```bash
/home/abhi/miniforge3/envs/metalium/bin/python experiments/qwen_phase_calibrated_20261028/run.py --dry-run
/home/abhi/miniforge3/envs/metalium/bin/python experiments/qwen_sampling_ranking_20261026/run.py --dry-run
```

Acceptance checks in the newer runners include zero exit status, exactly one
passing pytest case, exact prepared workload markers, one timing summary, the
expected selected mesh, positive finite metrics, correct batch throughput, and
no heartbeat failure. A printed timing followed by failed teardown is a failure.
Forced mesh runs must match their manifest; AUTO choices are checked against
host audit where implemented. Synthetic performance prompts do not establish
output correctness.

Use three successful repetitions per configuration for full comparisons; show
incomplete groups as incomplete. Compare matched workloads, sampling, precision,
trace, and implementations. Reused baselines retain their original provenance
and are not fresh runs. Timed-phase proxy is `batch * TTFT + (D - 1) * TPOT`,
excluding compilation and the first decode iteration.

The revised Qwen DP gate requires all 126 successes and AUTO within 1% of the
fastest median decode throughput at every batch before long context proceeds.
Its [validation record](qwen_sampling_ranking_20261026/generated/dp/validation.json)
is separate from the phase-calibration analysis. For phase calibration, report
exact winners and the 1% tolerance separately after the 105-run suite finishes;
CPU predictions alone do not establish hardware winners.

Host regression checks, when recovery or runner code changes, are in
`experiments/tests/`, `experiments/qwen_sampling_ranking_20261026/test_run.py`,
and `experiments/gemma_followups_20261026/test_runner.py`. Run the relevant files
with the Metalium Python environment and preserve the output in the suite's
validation logs. This documentation review did not rerun hardware experiments.

## Data organization and retention

| Artifact | Purpose |
|---|---|
| Dated suite directory | One workload/implementation/sampling experiment family |
| `manifest.json`, prompts, host audits | Exact scheduled commands, settings, fixtures, expected plans |
| `source_hashes.json`, source archives/patches | Frozen implementation provenance where provided |
| `status.json`, queue/runner log | Live scheduling and progress; not measurement truth by itself |
| `results.csv` / `measurements.csv` | Canonical latest per-ID outcomes, including explicit failures |
| `results.jsonl`, `attempts.jsonl`, `logs/` | Historical outcomes and raw attempts, heartbeats, recovery output |
| Summary/comparison Markdown and JSON | Derived statistics; always trace back to canonical data |
| `data/`, `plots/`, deck files, upload audits | Presentation snapshots, not additional measurements |
| `cache/` | Regenerable tensors, not benchmark evidence |

The [DP catalog](dp_catalog.json) and [combined export](dp_results/measurements.csv)
cover the older DP families and original Qwen default-sampling runs only. They
do **not** include the revised-ranking, phase-calibrated, or heuristic suites.
Refresh that export with `python experiments/export_dp_results.py`; keep the
newer suite tables separate to avoid mixing protocols or duplicate observations.

The original long-context suite remains authoritative at its existing `/tmp`
location so live references and reused baselines continue to resolve. A verified
workspace copy now lives in [long_context_archive_20261028](long_context_archive_20261028/).
Its [archive manifest](long_context_archive_20261028/ARCHIVE_PROVENANCE.json)
contains SHA-256 hashes for all 461 copied files (17,877,650 bytes), including
results, raw logs, prompts, manifests, scripts, and source patches/archives.
Only tensor caches, bytecode, and queue locks were excluded. Original absolute
paths are intentionally preserved inside archived records; resolve them against
the recorded source prefix when using the copy without the original checkout.

Figure/deck provenance is retained in `dp_figures_20261025/`,
`long_context_figures_20261026/`, `memory_first_20261025/figures/`,
`suite_updates_20261027/`, and `qwen_updates_20261028/`. CPU-only mesh probes and
cost diagnosis live in `mesh_diversity_20261026/` and
`qwen_cost_diagnosis_20261028/`. These are supporting artifacts, not new hardware
suite counts. Phase-calibration policy, calibration, and pending work remain
under `qwen_phase_calibrated_20261028/`.

This is local organization and retention, not an off-machine backup or Git
commit. Many generated artifacts are intentionally ignored/untracked. No raw
results, failed attempts, paused queues, or frozen runner sources were changed
by this review. Active runs keep adding evidence; rerun the audit for a fresh view.
