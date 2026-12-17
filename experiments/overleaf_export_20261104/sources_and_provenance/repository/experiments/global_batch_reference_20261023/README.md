# Queued measured-best reference

This sweep measures the alternatives to each auto-shard selection at fixed global
batches 1, 2, 4, 8, 16, 32, 64, and 128, for Llama-3.1-8B, Qwen2.5-7B, and
Phi-3.5-mini-instruct. Its candidate set is the 126 mesh/DP configurations admitted
by the preceding sweep's cost-model legality and memory checks, including 2x2
meshes and configurations using fewer than four chips.

The 24 automatically selected configurations reuse their three repetitions from
`../global_batch_auto_20261023/measurements.csv`. The remaining 102 configurations
receive three repetitions each: **306 additional hardware runs**. The combined
reference targets 378 samples. At global batch 128 there is only one supported
plan, so no additional alternative needs measurement there.

The runner waits for the current automatic-selection sweep to report completion
and its process to exit. If that sweep halts or exits before completion, this queue
blocks for inspection. The reference runs are serial; they do not overlap the
automatic-selection sweep. Each attempt has a 30-minute timeout. After a failed
attempt, both runners check that the device files have no users and run
`tt-smi -r 0,1` before retrying. Each repetition gets at most three attempts
(two resets/retries). A failed reset, busy devices, or three failed attempts
halts the sweep. Every attempt and reset log is retained, and only the final
attempt contributes a row to the measurement CSV.

The recovery launch uses `--allow-auto-gaps` to accept a preceding terminal
`complete_with_gaps` state. Qwen global batch 64 remains missing from the auto
measurements; reference comparisons retain that coverage gap. See
[`../DP_RECOVERY_20261024.md`](../DP_RECOVERY_20261024.md) for the investigation.

`run_candidate.py` pins the complete mesh/DP plan from `candidates.json` before
importing the demo. It preserves the selected parent mesh, descriptor and submesh,
including smaller DP degrees that `FORCE_MESH` alone cannot pin. Attention and MLP
placements continue to use the normal auto-shard implementation. This compares
mesh/DP candidates; it does not exhaustively search all per-layer placements.

The workloads match the preceding sweep: micro batch = global batch / DP,
max_seq_len=1024, 200 generation steps, EOS stopping disabled, host sampling,
performance precision, trace enabled, and the same prompt file. Weight caches
remain isolated by model/shape/DP and are reused across repetitions.

## Outputs

- `candidates.json`: frozen candidate set, predicted ranks and opening plans.
- `manifest.json`: exact 306-run schedule, commands and explicit environment.
- `status.json`, `runner.log`: queue state and progress.
- `logs/`, `measurements.csv`: new raw logs and per-run alternative measurements.
- `REFERENCE.md`: fastest observed plan at each global batch, auto-shard's pick,
  both median decode throughputs, and `(best - auto) / best` as a percentage.

The reference reports candidate coverage. A best-observed result is provisional
until all candidates have three successful samples. The comparison metric is
decode throughput; the optimizer estimates prefill-plus-decode completion time.
The measured best is restricted to the captured candidate set, models, precision
and workload. It does not establish a universal optimum.

Attach: `tmux attach -t global-batch-reference-20261023`.

Dry run: `python experiments/global_batch_reference_20261023/run.py --dry-run`.
The queued command and producer PID are recorded locally in `producer.json`.
