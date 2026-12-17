# Memory-first heuristic evaluation

Queued in tmux session **memory-first-baseline** after `long-context-runs` completes.
Attach with `tmux attach -t memory-first-baseline`. Progress is in
[generated/status.json](generated/status.json) and [generated/runner.log](generated/runner.log).
The running long-context checkout is unchanged. Hardware execution uses the frozen
`/tmp/tt-metal-memory-first` checkout and the existing `/home/abhi/tt-metal` build.

## Policy

“Our memory-first heuristic selects the smallest feasible device mesh, then selects
tensor placements that minimize communication volume divided by nominal link
bandwidth. It shares Auto-Shard’s feasibility checks and execution backend, but
uses no calibrated performance parameters.”

Enable with `AUTO_SHARD_OBJECTIVE=memory_first`; default `analytical` retains
Auto-Shard. Both mesh and live placement selection use this switch. The policy
uses the existing mesh candidates, legal placement enumerators, all-replicated
filter and memory checks. Lexicographic ranking is `(active chips, communication
seconds, replicas, mesh shape)`. Active chips include DP replicas when DP is used;
the primary comparison below disables DP. Fabric initialization can open more
chips than the model actively uses; report active model chips, not opened chips.

Communication includes attention and MLP contraction all-reduces and 2D output
restoration all-gathers, using BF16 activation bytes and padded prefill tokens
plus decode tokens. All-reduce volume is `2*(n-1)/n * payload`; all-gather volume
is `(n-1)/n * full output`. It excludes compute, launch latency, SDPA/KV time and
sampling costs. The existing topology table describes available routing wires.
Nominal assumptions from `_CABLE_BW`: QSFP_DD/WARP100 25 GB/s per wire, TRACE
12.5 GB/s. The repository labels these **placeholders**, not measured sustainable
rates. No ALPHA, BETA, TFLOPS, fitted sampling constants or context calibration
enters this heuristic. These estimates are ranking scores, not latency predictions.

The baseline inherits Auto-Shard's memory-model limitations (default weight
dtypes, activation reserve, minimum MLP reservation in the non-global path).
It does not claim stronger feasibility guarantees than Auto-Shard.

## Matched experiment

Models: Llama-3.1-8B, Qwen2.5-7B, Phi-3.5-mini-instruct. Three fresh-process
repetitions per selector and case: **126 entries**, including **63 heuristic**.

| Case | Prompt tokens | Decode steps | Batch |
|---|---:|---:|---:|
| short | 128 | 128 | 1 |
| short_long_output | 128 | 512 | 1 |
| medium | 2,048 | 128 | 1 |
| long | 8,192 | 128 | 1 |
| very_long | 16,384 | 128 | 1 |
| long_short_output | 16,384 | 32 | 1 |
| batch4 | 2,048 | 128 | 4 |

Exact-token fixtures are verified with cached tokenizers. Same full model layers,
performance precision, host sampling, reference Auto-Shard backend, trace,
KV allocation, fixed generation and DP=1 across both selectors. New runs alternate
selector order across repetitions. No tuning on these measurements.

Reuse successful Llama/Qwen AUTO measurements from the frozen long-context suite
only when source provenance, command settings, environment, prompt content and
parsed log checks agree. Up to 42 entries can be reused. Phi's 21 AUTO entries and
any missing/failed comparable AUTO entries run fresh. Old DP throughput numbers
are not substituted for different workloads. Reused observations retain original
log paths and provenance and introduce temporal separation; they are not paired
interleaved measurements. `long_context_source.patch` records their implementation.

Compare median prefill TTFT, TPOT, aggregate decode throughput and
`timed_phase_proxy_ms = batch * TTFT + (decode_steps - 1) * TPOT`.
This excludes compilation and the first decode iteration, and is not full request
latency. Report heuristic/Auto-Shard median time ratio, active chips, all individual
samples, standard deviation and success/attempt counts. A ratio >1 favors
Auto-Shard. Interpret cases with fewer than three successes as incomplete.
Synthetic performance prompts do not establish output accuracy.

## Outputs and recovery

- `generated/manifest.json`: exact commands and selected environment, no credentials.
- `generated/results.jsonl`, `results.csv`: per-run timings and failures, reuse flags.
- `COMPARISON.md`, `generated/summary.json`: continuously updated comparisons.
- `generated/logs/`: all process attempts and reset logs; no failed attempt overwritten.
- `generated/source.patch`, `source_files.tar.gz`, `source_hashes.json`: frozen
  implementation and validation hashes, checked before hardware starts.

The queue waits for a terminal completed long-context status, then acquires its
shared hardware lock and checks device users. If long-context **halts**, this queue
stays waiting so that resuming long-context remains safe. It never resets hardware
while waiting. Each run has a 30-minute timeout and up to three attempts; failed
attempts use the existing DP reset utility with idle-device checks and UMD/Luwen
fallback. A refused/failed reset or two consecutively exhausted runs halts this
queue. Resume with the same `--queue` command after diagnosis; attempted entries
are retained, and only unattempted entries resume.

```bash
/home/abhi/miniforge3/envs/metalium/bin/python experiments/memory_first_20261025/run.py --dry-run
/home/abhi/miniforge3/envs/metalium/bin/python experiments/memory_first_20261025/run.py --queue
```

Do not edit the frozen checkout while queued/running. Source changes fail the
pre-execution hash check rather than silently changing the experiment.

## Runner repair, 2026-10-26

The first launch failed during pytest startup because prompt paths in the runtime
checkout caused pytest to load a second root conftest (`--tt-arch` registered twice).
The runner now stages byte-identical prompts under the isolated test checkout and
records the executed command in each log. Models, objectives and workloads are
unchanged. Collection passes for all six model/selector combinations.

Restart with `--queue --retry-failed`. The JSONL journal keeps all prior failures;
CSV and comparisons use the latest outcome per run ID so retries do not inflate
repetition counts. Successful entries are skipped. Pytest setup failures halt
without hardware resets; imported successes do not clear consecutive hardware
failure counts. The original results and source hashes plus the revised runner
are preserved in `generated/runner_repair_20261026/`.
