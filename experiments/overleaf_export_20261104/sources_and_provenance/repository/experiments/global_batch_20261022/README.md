# Fixed-global-batch DP/TP experiments

Purpose: compare parallelism plans at the same number of concurrent requests,
addressing the fixed-micro-batch limitation of the previous Table III experiments.
The existing DP framework and optimizer are unchanged; each candidate is pinned.

| Global batch | TP4 / DP1 micro batch | TP2 / DP2 micro batch | TP1 / DP4 micro batch |
|---|---:|---:|---:|
| 4 | 4 | 2 | 1 |
| 8 | 8 | 4 | 2 |

Models: Llama-3.1-8B, Qwen2.5-7B, Phi-3.5-mini-instruct, full layer counts.
Three fresh-process repetitions per configuration, 54 runs, executed serially.
Plan order rotates per repetition. Every configuration uses all four chips.
Host sampling, performance precision, program trace enabled, fixed prompt source
`input_data_questions_prefill_128.json`, max sequence length 1024, generation limit
200, EOS stopping disabled. Page allocation scales with per-replica micro batch.
Model-native performance precision may differ across models; compare plans within
each model. First-run compilation is excluded by the demo's decode timing.

`Average speed` in each raw log provides aggregate decode tok/s and per-user tok/s.
The runner verifies their ratio equals the requested global batch and verifies
that replicated plans were rewritten to the expected DP degree.
These are decode-throughput measurements, not end-to-end serving/QoS benchmarks.

## Files and monitoring

- `manifest.json`: exact matrix, commands and selected environment overrides.
- `logs/`: complete stdout/stderr for every attempt.
- `runner.log`: overall progress.
- `status.json`: current run and completion/halt state.
- `results.csv`: per-run metrics, exit codes and failures.
- `SUMMARY.md`: medians and min–max across successful repetitions, updated live.
- `provenance/`: starting commit, status and working-tree patch.
- `cache/`: isolated weight caches by model, mesh and DP degree; potentially large.

Attach: `tmux attach -t global-batch-20261022`

Runner command (inside the activated host environment):
`/home/abhi/miniforge3/envs/metalium/bin/python experiments/global_batch_20261022/run.py`

Rerunning resumes after recorded attempts; failures are retained rather than
silently replaced. A timeout or two consecutive failures stops the sweep so a
wedged device is not repeatedly exercised. No automatic device reset is performed.
Each run has an external 30-minute timeout and a 30-second termination grace period.
Do not edit the model source while the sweep is running.
