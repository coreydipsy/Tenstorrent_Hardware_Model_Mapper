# Heuristic follow-ups: Llama 1B memory-first and Qwen default sampling

63 fresh runs, queued in `heuristic-followups` after the active
`qwen_phase_calibrated_20261028` suite reaches a completed state. A halted,
paused, missing, or running predecessor does not release this queue. No hardware
is held or reset while waiting. The shared hardware lock is acquired after the
predecessor completes, with a second dependency check before device recovery.

| Model | Objective | Sampling policy | Fresh runs |
|---|---|---|---:|
| meta-llama/Llama-3.2-1B | memory-first | Forced host, matching its completed max-TP/Auto-Shard comparison | 21 |
| Qwen/Qwen2.5-7B | memory-first | Default policy, FORCE_HOST_SAMPLING absent | 21 |
| Qwen/Qwen2.5-7B | max-TP | Default policy, FORCE_HOST_SAMPLING absent | 21 |

Seven unchanged cases and three independent process repetitions per selector:
128/128, 128/512, 2048/128, 8192/128, 16384/128, 16384/32 prompt/decode tokens
at batch 1, plus 2048/128 at batch 4. Exact prompt fixtures are copied byte-for-byte
from the completed max-TP manifests and checked again by real host preparation.
Full model layers, performance precision, fixed generation lengths, trace,
DP disabled, and context allocation match the preceding comparison.

Qwen selector order alternates by repetition. Default sampling means the model's
normal gate is active; it does not force device sampling. The existing backend
falls back to host sampling on 2D meshes and when the vocabulary threshold is
exceeded, so both heuristic-selected meshes may still use host sampling.
Inherited FORCE_* and PAD_MLP_CORES overrides are cleared. No default-policy
result is relabeled as a forced-host measurement or vice versa.

## Implementation and comparisons

The isolated `/tmp/tt-metal-heuristic-followups` checkout is a byte-identical copy
of the proven max-TP backend's model code. Both heuristics retain their shared
legal candidate enumeration, feasibility checks, uncalibrated communication
cost, and execution backend. No model or heuristic implementation changes are
introduced. Source and input hashes are checked before launch, after obtaining
the hardware lock, and before every case.

The completed [Llama 1B comparison](../max_tp_20261026/llama1b/COMPARISON.md)
provides the matched max-TP and analytical observations; those are not rerun or
counted among these 63 fresh jobs. Llama memory-first results use the same frozen
backend, prompts, command options and host-sampling policy.

Qwen's current [phase-calibrated Auto-Shard suite](../qwen_phase_calibrated_20261028/README.md)
contains the same default-sampling workload matrix, plus forced meshes. Its newer
selector calibration and padding-aware host ranking differ from this frozen
heuristic backend. Keep that comparator version explicit; its rows are not
silently merged or treated as identical-source measurements. The new Qwen results
provide a directly matched comparison between the two heuristics. Old forced-host
Auto-Shard measurements are not substituted for default-policy comparisons.

## Validation, recovery and output

Use the established execution tracker and device recovery utility: shared lock,
idle-device ownership checks, initial reset, fresh-process Ethernet heartbeat
before every attempt, fresh tensor cache per attempt, 30-minute external and
pytest timeouts, live PID/elapsed/log-size status, up to three attempts, and
bounded UMD/Luwen recovery after every failed hardware attempt, including the last.
A failed or refused reset, setup error, or two consecutive exhausted cases halts
the queue. Recovery never resets another process's devices.

Require one passing pytest test, exact prepared workload, expected objective
marker, audited mesh choice, a single timing summary, positive finite timings,
and correct throughput for the batch. Successful timings are separate from failed
attempts. Every retry and raw log is retained; resuming preserves completed work.

- [Status](generated/status.json) and [runner log](generated/runner.log)
- [Results table](RESULTS.md), [CSV](generated/results.csv), [summary](generated/summary.json)
- `manifest.json`, `host_audit-*.json`, `source_hashes.json`, `sources.tar.gz`
- Append-only `results.jsonl`, `attempts.jsonl`, and `logs/` including resets

Report medians and sample standard deviations. Three successes are required per
configuration. Timed-phase proxy is batch × TTFT + (decode steps − 1) × TPOT;
it excludes compilation and the first decode iteration. Performance prompts do
not establish output accuracy.

```bash
python experiments/heuristic_followups_20261028/run.py --dry-run
python experiments/heuristic_followups_20261028/run.py --queue
# Explicitly retry failed entries without discarding history:
python experiments/heuristic_followups_20261028/run.py --queue --retry-failed
```
