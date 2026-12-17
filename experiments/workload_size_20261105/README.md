# Workload-size heuristic evaluation

Frozen, uncalibrated rule: W = batch × prompt tokens. Select 1x1 when W <= 1024,
1x2 when 1024 < W <= 4096, and 1x4 otherwise. Output length and model identity do
not enter this rule. Do not tune thresholds from these results. Report wins and
losses against AUTO. Keep existing legality/memory checks and nominal-communication
placement selection used by the earlier heuristic baselines. If a preferred mesh
is infeasible, choose the smallest legal mesh at least as large, favoring a line
topology; smaller legal meshes are a last resort. No DP support is added.

105 fresh hardware invocations: four models × seven workloads × three repetitions
with forced host sampling, plus Qwen's seven default-sampling workloads × three
repetitions. Models: Llama-3.1-8B, Qwen2.5-7B, Phi-3.5-mini, Llama-3.2-1B.
Cases S/D/B: 128/128/1, 128/512/1, 2048/128/1, 8192/128/1, 16384/128/1,
16384/32/1, 2048/128/4. Expected meshes: 1x1, 1x1, 1x2, 1x4, 1x4, 1x4, 1x4.

Byte-identical prompts and settings come from max_tp_1x4_20261102. Full layers,
performance precision, trace, fixed output lengths, EOS disabled, and DP=1 are
preserved. `/tmp/tt-metal-workload-size` is an isolated copy of the frozen max-TP
1x4 backend, with only the new heuristic selector and tests changed. The active
workspace and earlier frozen backends are not modified. Host preparation audits
all 35 model/sampling/workload configurations with accelerator APIs forbidden.

The existing serial runner, guarded UMD/Luwen reset, attempt tracker and parser
are reused. Queue waits for predecessor completion, the shared hardware lock,
and idle device files; it releases the lock and waits if another owner appears.
Initial reset happens only after acquiring ownership and verifying idle devices.
Each attempt gets a fresh Ethernet heartbeat check and tensor cache; process and
pytest timeouts are 30 minutes; maximum three attempts. Recovery also runs after
the final failed attempt. Setup/recovery failure or two consecutively exhausted
cases halt the queue. Resuming retains successful IDs and all raw attempt logs.
Source hashes are checked before launch, after acquiring the lock and before each
case. Acceptance checks one passing pytest, exact workload markers, audited mesh,
positive finite metrics, aggregate throughput and Ethernet health.

All new results are fresh. `generated/previous_results.json` snapshots historical
AUTO baselines; they are never counted as new runs. Qwen default AUTO used a later
calibrated backend, so that comparison is not a controlled selector-only ablation.
Ratios require three successes per configuration; host/default stay separate.

Session: `workload-size-20261105`. Controller: `generated/queue.log`.
Live status: `generated/status.json`. Canonical table: `generated/results.csv`.
History: `generated/results.jsonl`, `attempts.jsonl`, `logs/`. Frozen manifest,
source hashes/archive, policy patch, collection and host-audit logs are retained.
Summary: [COMPARISON.md](COMPARISON.md). Checks: [shared protocol](../TEST_RUN_TRACKING.md).

Using `/home/abhi/miniforge3/envs/metalium/bin/python` from `/home/abhi/tt-metal`:

```bash
python experiments/workload_size_20261105/run.py --dry-run
python experiments/workload_size_20261105/run.py --queue
# After diagnosing a halted run; preserves successful IDs and all attempts:
python experiments/workload_size_20261105/run.py --queue --retry-failed
```
