# Llama-3.2-1B DP sweep

Extend the three-model global-batch sweep to `meta-llama/Llama-3.2-1B`.
Eight global batches: 1, 2, 4, 8, 16, 32, 64, 128. Enumerate all supported
1x1, 1x2, 2x2, and 1x4 meshes and replica counts preserving the global batch.
Expected coverage: 42 plans × three fresh-process repetitions = 126 runs,
including 24 actual AUTO runs and 102 forced-plan alternatives. Rotate plan
order across repetitions. No historical measurements are reused.

Forced host sampling matches the original Llama/Phi DP policy and earlier Llama
1B heuristic tests. Use the same short-question prompt file, all 16 layers,
performance precision, trace, 1,024-token KV capacity, 200 requested generation
steps, EOS disabled, and supported per-replica batches 1–32. Llama 1B is a base
model, so instruction formatting is explicitly disabled. Qwen default-policy
results remain a separate sampling-policy comparison.

Execution uses `/tmp/tt-metal-llama1b-dp`, an isolated copy of the proven Llama
1B `/tmp/tt-metal-max-tp` model backend. This backend has context-aware ranking;
it is newer than the original Llama/Phi DP sweep. Preserve that version
distinction when comparing results. No cost-model or runtime changes are made.
Actual host preparation, with hardware APIs forbidden, audits all 42 plans,
prompt lengths, full layer count, and replica grouping. AUTO winners are
predictions, not forced to match any measured winner.

Use the established attempt tracker and recovery code: shared hardware lock,
idle-device ownership checks, initial guarded reset, fresh-process Ethernet
heartbeat before each attempt, fresh tensor cache per attempt, 30-minute
external and pytest timeouts, three attempts maximum, bounded UMD/Luwen reset
after failures including the final attempt. Setup/recovery failure or two
consecutive exhausted cases halt the queue. Source/input hashes are checked
before launch, after acquiring the lock, and before every case. Resuming retains
successful IDs and append-only result/attempt logs. Gemma remains untouched.

Acceptance requires zero exit, a passing pytest case, exactly one timing and
selected-plan summary, audited mesh/DP/microbatch, prepared prompt/decode
markers, finite positive metrics, correct global-batch throughput and healthy
Ethernet. Report median aggregate decode throughput and AUTO gap to the best
tested plan. Ranking estimates prefill plus decode; the metrics differ. At
batch 128 only one plan is supported. The 1% comparison is reported separately
from successful execution; it does not trigger model tuning.

Session: `llama1b-dp-20261104`. Status: `generated/status.json`.
Canonical data: `generated/results.csv`; raw history: `results.jsonl`,
`attempts.jsonl`, and `logs/`. Summary: [RESULTS.md](RESULTS.md).

```bash
/home/abhi/miniforge3/envs/metalium/bin/python experiments/llama1b_dp_20261104/run.py --dry-run
/home/abhi/miniforge3/envs/metalium/bin/python experiments/llama1b_dp_20261104/run.py --queue
# Only after diagnosing failures; preserves successes:
/home/abhi/miniforge3/envs/metalium/bin/python experiments/llama1b_dp_20261104/run.py --queue --retry-failed
```
