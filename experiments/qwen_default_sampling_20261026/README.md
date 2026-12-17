# Qwen DP with the default sampling policy

This separate DP experiment leaves `FORCE_HOST_SAMPLING` **unset** for both cost
model ranking and execution. It does not force device sampling: the model's
normal vocabulary/mesh constraints still select host fallback where needed.
The analytical cost model is explicitly selected.

Global batches: 1, 2, 4, 8, 16, 32, 64, 128. Each automatically chosen plan gets
three repetitions (24 runs), followed by three repetitions of every other
supported candidate (102 runs). All 42 candidates are re-ranked under the
default sampling policy. Alternatives are forced using the existing frozen-plan
wrapper; automatically selected plans go through ordinary selection.

The prompts, performance precision, 1024 maximum sequence length, 200 decode
steps, EOS behavior and tracing match the preceding forced-host DP sweep. The
shared weight caches remain separated by model, per-replica mesh and DP degree.
The observed metric is aggregate decode throughput; predictions include a
prefill-plus-decode workload proxy. Do not mix these measurements with the
forced-host suite when calculating medians or heatmaps.

## Queue and hang recovery

The controller waits for the long-context and memory-first suites to finish,
and for the Qwen G64 retry to finish or halt with a successful cleanup reset.
It rechecks those dependencies after acquiring the common hardware lock.
Unreadable, running or unresolved predecessor states block device access.

Every attempt has a five-minute timeout, TERM followed by KILL after 30 seconds.
At most three attempts are allowed per repetition, with idle-device-guarded
resets between failures. Resets use the existing UMD/Luwen fallback helper.
An exhausted configuration gets a final cleanup reset while the hardware lock
is still held. If cleanup succeeds, its other repetitions are deferred and
independent configurations continue. If cleanup fails or devices are busy, the
sweep stops and records the need for a hardware check. There is no unbounded
retry loop. Frozen source hashes are checked before execution.

## Outputs

- `manifest.json`: exact commands, explicit environment and source hashes.
- `candidates.json`: default-policy predictions, full mesh plans and placements.
- `auto/measurements.csv`: actual auto-selected configurations, canonical DP schema.
- `reference/measurements.csv`: alternative plans, same schema.
- `auto/logs/`, `reference/logs/`: every attempt, retry and cleanup reset.
- `status.json`, `deferred.json`, `runner.log`: queue, failures and missing coverage.
- `SUMMARY.md`: measured auto pick, best observed candidate and repeat coverage.

Tmux: `dp-qwen-default-20261026`.

Prepare: `python run.py --prepare`; validate without device access: `python run.py --dry-run`;
run or resume the serial queue: `python run.py --queue` (use the metalium Python environment).
