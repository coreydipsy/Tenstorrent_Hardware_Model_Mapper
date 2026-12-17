# Gemma-3-27B: Auto-Shard versus memory-first

42 fresh measurements: seven workloads × two objectives × three repetitions.
The suite uses `google/gemma-3-27b-it`, the cached checkpoint used by earlier
Gemma tests. It is queued in tmux **gemma-memory-first** after the active Qwen
default-sampling suite completes. Hardware access uses the shared experiment lock.

## Same comparison, Gemma execution

Both objectives enter `simple_text_demo_auto_shard.py`, which imports
`gemma_dispatch` and selects Gemma ModelArgs, GemmaTransformer and
GemmaTransformerBlock. The Gemma path retains its embedding scaling, unit-offset
normalization, extra pre/post feed-forward norms and sliding-window attention.
The host audit checks the real dispatch, 62 layer entries, BF16 KV metadata,
exact prepared token lengths, and both selectors for every workload, with device
APIs disabled. CPU regression tests: 92 passed.

Gemma's existing performance precision overrides apply to **both** objectives:
BFP4 FF1/FF3; BF16 QKV, output projection and KV cache; Gemma-specific fidelity
settings. These are not the other models' default precision. We retain them for
a matched within-Gemma comparison. Both use full layers, host sampling, DP=1,
reference modules, trace, identical raw prompts, KV capacities and fixed output
lengths. No calibrated parameter is changed or fitted for this experiment.

The frozen source is `/tmp/tt-metal-gemma-memory-first`. It is copied from the
completed baseline implementation with one host-preparation fix: preserve the
ModelArgs subclass when resolving per-device prefill chunk limits, so Gemma's
`super()` call works. This affects both objectives identically. Completed suites
and the running Qwen source remain unchanged. `source.patch`, `sources.tar.gz`
and `source_hashes.json` preserve the evaluation code.

## Workloads and host-side predictions

These are predictions from the real input preparation path, not measurements.

| Workload | Prompt tokens | Decode steps | Batch | Memory-first | Auto-Shard |
|---|---:|---:|---:|---|---|
| short | 128 | 128 | 1 | 2×2 | 1×4 |
| short_long_output | 128 | 512 | 1 | 2×2 | 1×4 |
| medium | 2,048 | 128 | 1 | 2×2 | 1×4 |
| long | 8,192 | 128 | 1 | 2×2 | 1×4 |
| very_long | 16,384 | 128 | 1 | 1×4 | 1×4 |
| long_short_output | 16,384 | 32 | 1 | 1×4 | 1×4 |
| batch4 | 2,048 | 128 | 4 | 2×2 | 1×4 |

All selected plans use four active chips: the shared pre-open feasibility check
rejects 1×1 and 1×2. This primarily tests topology and tensor-placement choices
at equal chip counts. The existing pre-open weight-memory approximation still
uses default BFP8 weight bytes, while Gemma's live checks use its actual precision;
we retain that shared Auto-Shard limitation rather than changing the candidate
filter for one objective. Host audit success does not prove hardware feasibility.
Failures and exhausted retries are retained, not treated as timings.

Historical Gemma numbers in `auto_shard/results.md` do not match this complete
prompt/precision/context matrix, so both objectives are measured fresh. Comparisons
use medians of three successful repetitions, with prefill, decode TPOT, throughput,
and `batch × TTFT + (D−1) × TPOT` timed-phase proxy. The proxy excludes compilation
and the first decode iteration. Synthetic prompts do not establish output quality.

## Queue and outputs

- `generated/manifest.json`: exact 42-run schedule, alternating objective order
- `generated/host_audit.json`: actual host workload and selected mesh per case
- `generated/status.json`, `generated/runner.log`: queue progress
- `generated/logs/`: all attempts and guarded reset logs
- `generated/results.jsonl`: append-only attempt history
- `generated/results.csv`, `generated/summary.json`, `COMPARISON.md`: latest outcomes

The repaired baseline runner stages prompts inside the test checkout to avoid
loading two pytest root configurations. After acquiring the hardware lock, the runner performs an initial guarded reset.
Every attempt checks Ethernet heartbeats through fresh UMD topology discovery
before starting the model. Both pytest and the external watchdog allow 30 minutes.
There are at most three attempts, with idle-device-guarded UMD/Luwen reset fallback
after each failure, including the final failed attempt. A fresh tensor-cache path
is used for every attempt (the same cache isolation as the repaired long-context
suite); no HF weights or prior diagnostics are deleted.

The tracker updates `status.json` every 10 seconds during model execution with
PID, elapsed time, attempt number, log path/size/last modification, successful and
failed counts. `attempts.jsonl` retains every individual outcome and heartbeat,
reset and tensor-cache paths. Pytest setup failures stop without reset. Two
consecutive exhausted hardware runs or any failed/refused reset halt the queue.
A halted Qwen predecessor keeps this suite waiting.

```bash
/home/abhi/miniforge3/envs/metalium/bin/python experiments/gemma_memory_first_20261026/run.py --dry-run
/home/abhi/miniforge3/envs/metalium/bin/python experiments/gemma_memory_first_20261026/run.py --queue --retry-failed
tmux attach -t gemma-memory-first
```

## Requeue after runtime failures

`resume.py --queue --retry-failed` retains successful results and continues new
configurations. Failures confirmed by actual logs as runtime DRAM OOM or unsupported
sliding-window chunked prefill, after successful recovery, remain failures; later
identical repetitions are explicitly deferred rather than repeatedly resetting the
same failing configuration. No topology, precision, workload or selector is changed.
Unexpected failures still trigger the normal stop/recovery policy. Coverage gaps
are exported to `generated/coverage_gaps.json`; `complete_with_gaps` means the
queue finished accounting for its entries, not that all measurements succeeded.
