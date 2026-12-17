# Model-weighted workload heuristic evaluation

Policy frozen before timing: estimate dense matrix parameters applied per token,
P = L * (d*qkv + heads*head_dim*d + 3*d*intermediate) + d*vocabulary.
This includes attention, gated MLP and output projection; excludes embedding
lookups, normalization and biases. It is a compute-size proxy, not the exact
stored parameter count. Score Q=P*batch*prompt_tokens. Choose the smallest
n in {1,2,4} satisfying Q/n <= 8192 billion parameter-token products, capped at4.
Prefer 1xn. The budget is an uncalibrated reference of 8 billion dense parameters
times 1024 prompt tokens per chip, not fitted to measured outcomes. Do not tune
it after seeing results. Report both wins and losses against Auto-Shard.

Same legality, memory feasibility and nominal-communication placement selection
as existing heuristics. If the preferred mesh is infeasible, choose the smallest
legal mesh at least as large, favoring line topology; smaller meshes last.
DP is disabled. No decode-length, communication-time or measured throughput
prediction enters the chip-count rule.

105 fresh runs: four models * seven workloads * three repetitions with host
sampling, plus 21 Qwen default-sampling runs to match the existing figures.
Prompts/settings are copied byte-for-byte from max_tp_1x4_20261102. Full layers,
performance precision, trace, fixed output length, EOS disabled and DP=1 match.
Backend /tmp/tt-metal-model-workload is an isolated copy of the frozen workload
heuristic backend. Earlier frozen backends and measurements stay unchanged.

Reuse the serial runner and guarded UMD/Luwen recovery. Wait for the completed
workload-size predecessor, shared hardware lock and idle device files; never
reset while waiting. Reset after ownership and idle verification. Each attempt
has fresh Ethernet heartbeat and tensor cache, 30-minute process/pytest limits
and at most three attempts. Recovery also follows a final failed attempt.
Setup/recovery failure or two consecutively exhausted cases halt the queue.
Resume retains successful IDs, all attempts and raw logs. Source hashes are
checked before launch, after hardware ownership and before every case.

Before launch: regression checks, pytest collection, 35 host-only preparation
audits with accelerator APIs forbidden, source freeze, dry-run. Acceptance:
exact workload and heuristic markers, audited mesh, one passing pytest,
positive finite timings and throughput consistency, no heartbeat failure.

Historical Auto-Shard measurements remain separate in previous_results.json;
they are not fresh runs. Qwen default Auto-Shard used a later calibrated backend,
so that comparison is not a controlled selector-only ablation. Ratios require
three successes per configuration. Host/default results stay separate.

Session: model-workload-20261109. Progress: generated/status.json and queue.log.
Canonical results: generated/results.csv; full history: results.jsonl,
attempts.jsonl and logs/. Provenance: manifest.json, model configs, prompts,
host audits, source_hashes.json, sources.tar.gz and objective.patch.
Summary: COMPARISON.md. Shared protocol: ../TEST_RUN_TRACKING.md.

Use /home/abhi/miniforge3/envs/metalium/bin/python:

```bash
python experiments/model_workload_20261109/run.py --dry-run
python experiments/model_workload_20261109/run.py --queue
# Only after diagnosing a halted run; retains successful IDs and attempt history.
python experiments/model_workload_20261109/run.py --queue --retry-failed
```

After all 105 successes, add Model-weighted workload as a sixth row to all four
model heatmaps. Keep caption-free PNGs, model-only titles and Auto-Shard labels.
Publish the plots and refreshed ZIP together with the held global label update.
