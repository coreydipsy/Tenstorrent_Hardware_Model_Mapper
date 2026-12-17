# Max-TP heuristic comparison

This is the opposite mesh-size policy to the memory-first baseline:

- Enumerate the same meshes and placements as Auto-Shard
- Apply the same legality and memory checks
- Select the largest feasible TP mesh
- Among equal-size meshes, minimize communication volume divided by nominal link bandwidth
- Use the same uncalibrated placement cost and execution backend as memory-first

Enable with `AUTO_SHARD_OBJECTIVE=max_tp`. Ranking is `(-TP chips, communication seconds, replicas, shape)`.
TP counts chips per model mesh, not DP replicas. These evaluations disable DP.
The communication function, nominal cable bandwidths, candidate enumeration,
precision, full model layers, sampling, and execution backend are unchanged from
[memory-first](../memory_first_20261025/README.md). Nominal cable bandwidths are
repository assumptions, not fitted measurements. The heuristic inherits the same
feasibility-model limitations; runtime OOM remains a failed result.

## Workloads and comparison

Llama-3.1-8B, Qwen2.5-7B, Phi-3.5-mini-instruct, plus **meta-llama/Llama-3.2-1B**.
All use exact-token raw prompts, performance precision, host sampling, trace,
fixed output length, and the frozen long-context-aware Auto-Shard backend.

| Case | Prompt tokens | Decode steps | Batch |
|---|---:|---:|---:|
| short | 128 | 128 | 1 |
| short_long_output | 128 | 512 | 1 |
| medium | 2,048 | 128 | 1 |
| long | 8,192 | 128 | 1 |
| very_long | 16,384 | 128 | 1 |
| long_short_output | 16,384 | 32 | 1 |
| batch4 | 2,048 | 128 | 4 |

Three fresh-process repetitions per selector/case: **168 comparison entries**,
84 max-TP and 84 analytical. The first group has 126 entries: 63 new max-TP runs
and 63 reusable analytical observations from the previous matched comparison.
Reuse requires identical workload settings, environment, prompt bytes, verified
backend provenance, and a successfully reparsed original log. Any nonmatching
analytical observation runs fresh. Reused observations are temporally separated,
not new interleaved pairs. Existing memory-first results remain available for a
three-way comparison; do not count them as fresh measurements.

The additional Llama-3.2-1B group has 42 fresh entries, including analytical
comparisons. Access was granted and the base checkpoint downloaded at revision
`4e20de362430cd3b72f300e6b0f18e50e7166e08`. Exact-token prompts, actual host
preparation and both pytest entrypoints are validated before the group is queued.
The prepared queue starts after the first group completes, using the same
hardware lock and recovery tracker. It no longer polls for model access.

Compare median TTFT, TPOT, aggregate decode throughput, active mesh size and
`batch * TTFT + (decode steps - 1) * TPOT`. This timed-phase proxy excludes
compilation and the first decode step; it is not full request latency. Ratios
above 1 favor Auto-Shard. Standard deviations and every sample are retained.
Fewer than three successful repetitions is an incomplete case. These performance
prompts do not establish output accuracy.

## Queues and recovery

- `tmux attach -t max-tp-baseline`: three cached models
- `tmux attach -t max-tp-llama1b`: prepared; waits for the first group
- [Main status](generated/status.json), [main comparison](COMPARISON.md)
- [Llama 1B status](llama1b/generated/status.json), [Llama 1B comparison](llama1b/COMPARISON.md)

Gemma long-context and DP are paused at the user's request. This suite uses
`/tmp/tt-metal-max-tp`, copied from the previous frozen baseline checkout with
only the objective-selection delta; old checkouts and measurements stay intact.
`generated/objective.patch` records that delta. Both groups share the existing
hardware lock, idle-device checks, initial reset, Ethernet heartbeat preflight,
30-minute timeout, live PID/log tracker, three-attempt limit, and guarded reset
after every failed attempt (including the final one). Setup/recovery failures
or two consecutive exhausted hardware runs halt the queue for diagnosis.

Each group stores `manifest.json`, exact prompts, `source_hashes.json`,
`sources.tar.gz`, host audits, collection logs, `attempts.jsonl`, canonical
`results.csv`, append-only `results.jsonl`, `summary.json`, and all reset logs.
The source hashes are checked before launching and again after acquiring the
hardware lock. Resume skips attempted entries; `--retry-failed` explicitly
retries failed entries without discarding history.

```bash
/home/abhi/miniforge3/envs/metalium/bin/python experiments/max_tp_20261026/run.py --dry-run
/home/abhi/miniforge3/envs/metalium/bin/python experiments/max_tp_20261026/run.py --queue
/home/abhi/miniforge3/envs/metalium/bin/python experiments/max_tp_20261026/run.py --group llama1b --queue
```
