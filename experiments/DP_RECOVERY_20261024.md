# DP sweep recovery — 2026-10-24

The automatic-selection sweep stopped on `qwen_g64_auto_r1`: Qwen2.5-7B,
global batch 64, TP2/DP2, micro batch 32. Three attempts timed out during
prefill despite device resets. Its failed canonical CSV row and all attempt
logs are retained. The preceding 14 successful measurements remain valid.

## Investigation

Diagnostic artifacts are under
`global_batch_auto_20261023/logs/prefill_diagnosis/`, outside the canonical
measurements CSV. Checks included synchronous host readback, eager prefill,
both together, linear two-chip collectives, per-prompt device synchronization,
and topology discovery before opening devices. None resolved the normal run.
All temporary model/generator/topology edits were reverted.

A native stack from an uninstrumented hang showed the host waiting for command
queue space while submitting an all-gather; this locates the host stall but
does not identify the device operation that caused it. With per-prompt
synchronization, a prefill prompt itself stopped completing.

One full diagnostic passed with Watcher kernel instrumentation, pre-open topology
discovery, and per-prompt synchronization (`preprobe_watcher/qwen64_a.log`, exit
0, all 200 decode steps). Watcher dispatch/ethernet instrumentation was disabled
because the full instrumented dispatch binary exceeded the device code region.
The successful instrumented sample is **not a benchmark result** and is excluded
from every canonical CSV and comparison. The next diagnostic repeat was stopped.
This suggests timing sensitivity, but the underlying cause remains unresolved.

## Resumed schedule

The normal auto sweep resumes with `--defer qwen:64`. It retains the failed
first repetition and defers the two unattempted repetitions of that configuration.
The first resumed case, Qwen global batch 128, passed normally at 1773.07 aggregate
decode tok/s; the runner then advanced to Phi global batch 1. This brings the auto
sweep to 15 successful samples and one failed sample. All other models and batches
retain their original commands, sampling mode, tracing, and measurement settings.

`deferred.json` records the missing run IDs explicitly. After all runnable cases
finish, the auto status is `complete_with_gaps`, with separate failed/deferred
lists. A deferred test produces no fabricated measurement row. The target
remains 72 samples; with this deferral, at most 69 can be successful.

The reference queue is restarted with `--allow-auto-gaps` and waits for the new
auto runner PID to exit. This lets the 306 alternative-plan runs proceed while
preserving the missing auto-pick coverage at Qwen batch 64. Its comparison remains
provisional where samples are missing. Both runners still halt if a new case
exhausts its three attempts or a reset cannot safely complete.

## Hardware recovery

Resets check that neither card has a device-file user. The reset utility uses
system Python dependencies (`PYTHONNOUSERSITE=1`, no inherited `PYTHONPATH`);
stale user-site dependencies previously broke the utility. If the default UMD
reset fails, the helper rechecks that the devices are idle and tries the utility's
Luwen backend. Reset output is retained beside the failed attempt. A reset
failure stops further device access by the runner.

Validation: 14 host-only tests cover recovery, preserved logs, bounded retries,
deferral accounting, and the reference queue's explicit acceptance of missing
auto samples. These tests do not establish that the prefill hang is fixed.

For later parsing, use [DP_RESULTS.md](DP_RESULTS.md) and the canonical CSVs.
Do not include instrumented diagnostics or retry archives in throughput medians.

## Qwen retry queued on 2026-10-26

`global_batch_auto_20261023/retry_qwen64.py` is queued in tmux session
`dp-qwen64-retry-20261026`, after both the long-context and memory-first suites.
It acquires their shared hardware lock and checks device idleness before resetting.
It targets the three original Qwen global-64 repetitions (TP2/DP2, micro batch 32),
using the analytical objective, original workload and trace settings, and no Watcher.
Each attempt is limited to five minutes, with at most three attempts per repetition.
It stops if a repetition still fails or queued source files have changed.
The timeout sends TERM at five minutes and KILL after another 30 seconds. After
the final failed attempt, the retry performs an idle-guarded cleanup reset while
still holding the hardware lock, then stops without attempting later repetitions.
A failed cleanup is recorded with `requires_hardware_check=true`. Unreadable or
halted predecessor statuses never count as completion, and predecessor state is
checked again after acquiring the hardware lock. The queued controller was
restarted with these protections; the other experiment controllers were untouched.
Twenty-one host-only tests passed for retry isolation, timeout guards, bounded
recovery, idle checks, preservation of failed-result CSVs, and cleanup failures.

Status, source hashes, commands, attempts and reset logs are retained under
`global_batch_auto_20261023/logs/qwen64_retry_20261026/`. Only successful retries
replace missing/failed canonical rows. Previous CSV snapshots are archived there;
reference comparisons and the combined DP export refresh after each success.
The PowerPoint remains the previously uploaded snapshot until explicitly refreshed.
