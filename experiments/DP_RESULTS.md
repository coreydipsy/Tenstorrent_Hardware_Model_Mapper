# DP test results: layout and parsing

All experiments are explicitly identified as the **DP suite** in
[`dp_catalog.json`](dp_catalog.json). Paths in that catalog are relative to the
repository root. [`DP_EXPERIMENTS.md`](DP_EXPERIMENTS.md) describes the methods.

## Canonical files

| DP experiment ID | Canonical measured data | Contents |
|---|---|---|
| `dp_fixed_micro_historical` | `models/tt_transformers/tt/auto_shard/results.md` | Historical fixed-micro-batch tables; no canonical per-run CSV |
| `dp_fixed_global_20261022` | `experiments/global_batch_20261022/results.csv` | Completed forced-plan tests, global batches 4 and 8 |
| `dp_auto_global_20261023` | `experiments/global_batch_auto_20261023/measurements.csv` | Automatically selected plans, global batches 1–128 |
| `dp_reference_global_20261023` | `experiments/global_batch_reference_20261023/measurements.csv` | Forced alternative candidates, global batches 1–128 |
| `dp_qwen_default_auto_20261026` | `experiments/qwen_default_sampling_20261026/auto/measurements.csv` | Qwen automatic selections with `FORCE_HOST_SAMPLING` unset |
| `dp_qwen_default_reference_20261026` | `experiments/qwen_default_sampling_20261026/reference/measurements.csv` | Qwen alternative plans with `FORCE_HOST_SAMPLING` unset |

The Qwen default-policy sweep has 24 auto runs and 102 alternative runs. Its
`selection_mode` values explicitly include `default_sampling` in the combined
export. Keep these experiments separate from the forced-host suite: candidate
rankings, execution sampling paths and measured winners may change. See its
[protocol](qwen_default_sampling_20261026/README.md) for recovery and deferral rules.

The reference CSV appears when its first test finishes. The reference summary
also uses the auto-pick CSV, but does not duplicate those measurements in its own
CSV. Every live runner writes a result after each completed repetition. An
in-progress repetition is represented in `status.json` and its log, not yet in
the measurements CSV.

## Export a single labeled CSV

From the repository root:

```bash
python experiments/export_dp_results.py
```

This creates `experiments/dp_results/measurements.csv` and a JSON sidecar with
export time and per-experiment coverage. Rerun it to refresh the snapshot.
An alternate destination is supported with `--output /path/to/dp_measurements.csv`.

Every exported row contains `suite=dp`, `experiment_id`, `stage`,
`selection_mode`, the measurement fields below, and repository-relative
`source_csv` / `source_log` paths. `(experiment_id, id)` is the unique key.
The exporter reads only the catalog's canonical CSVs, validates their schema
and batch invariants, and does not merge predictions or archived attempts.
The historical Markdown-only stage is listed in export coverage rather than
converted into invented per-run samples.

```python
import pandas as pd

df = pd.read_csv("experiments/dp_results/measurements.csv")
ok = df[df.status.eq("ok")]
summary = ok.groupby(
    ["experiment_id", "model", "global_batch", "shape", "dp", "micro_batch"]
).decode_tok_s.agg(["count", "median", "min", "max"])
```

For the measured-best comparison, combine the `dp_auto_global_20261023` and
`dp_reference_global_20261023` rows before grouping by model/global batch/plan.
Do not silently pool the earlier forced-plan sweep with those repetitions.

## Measurement schema

All canonical CSVs share these columns:

| Column | Meaning |
|---|---|
| `id` | Stable test/repetition identifier within its experiment |
| `model` | `llama`, `qwen`, or `phi`; full Hugging Face model ID is in the manifest |
| `global_batch` | Total concurrent requests |
| `micro_batch` | Requests per replica; `micro_batch * dp == global_batch` |
| `dp` | Number of model replicas |
| `shape` | Per-replica mesh, e.g. `1x2` or `2x2`; its product is the devices allocated per replica |
| `repeat` | Repetition index, usually 1–3; retries keep the same index |
| `status` | `ok` or `failed`; filter to `ok` for performance aggregation |
| `returncode` | Process exit code; metric validation can mark a run failed even with exit code 0 |
| `decode_tok_s` | Aggregate decode tokens/second across the global batch |
| `decode_tok_s_user` | Decode tokens/second per user |
| `decode_ms` | Mean decode iteration latency in milliseconds |
| `log` | Final attempt's raw log, relative to that experiment directory |

CSV metrics are the demo's rounded output values. Missing metrics are empty,
not zero. Failed rows must not contribute to medians or throughput comparisons.

## Commands, logs, retries and predictions

Each directory's `manifest.json` records exact commands and selected environment
settings. Each test log starts with its run metadata. `status.json` records
running/queued/recovering/complete/halted state; `runner.log` records transitions.
An auto sweep resumed with `--defer MODEL:GLOBAL_BATCH` also writes
`deferred.json`. Deferred run IDs have no CSV row. If any failed or deferred
samples remain, its terminal state is `complete_with_gaps`, not `complete`.
The reference queue accepts this state only with `--allow-auto-gaps`; comparisons
still report the actual successful coverage. See [recovery notes](DP_RECOVERY_20261024.md).

Attempts are never overwritten by the recovery-enabled runners:
`<id>.log`, `<id>.attempt-01.log`, etc. A reset's output is stored next to its
attempt as `<attempt>.reset.log`. Only the final result is added to the canonical
CSV; a successful retry is one sample, not an extra repetition. Earlier manual
retry archives live under `logs/retry_*/` and are excluded from exports. Avoid
recursively globbing for CSV files, which would include these archived snapshots.

`predictions.csv` and `rankings.json` contain cost-model estimates, not measured
throughput. `SUMMARY.md`, `MEASUREMENTS.md`, and `REFERENCE.md` are convenient
human-readable summaries; parse the canonical CSVs for analysis.

Live measurements, logs, recovery archives, and weight caches are kept locally
and generally Git-ignored. The completed fixed-global-batch results are committed.
The catalog, parsing guide, and exporter do not require moving or renaming live
experiment directories. Keep the experiment directories when archiving the run;
Git alone is not a backup of live logs or measurements.
