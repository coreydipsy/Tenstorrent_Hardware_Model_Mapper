# Run snapshot — 2026-10-28

Observed at **2026-10-27T23:55:24.232685+00:00**. Live statuses supersede this snapshot.

Audit scope: canonical CSV uniqueness, manifest membership where present, journal/CSV field agreement, raw-log and heartbeat references, historical journal log references, positive finite successful metrics, zero exits, and status/completed counts. No issues found.

| Suite | State | Rows / target | Successful | Failed | Deferred rows | Reused | Canonical data |
|---|---|---:|---:|---:|---:|---:|---|
| Fixed global batch | complete | 54/54 | 53 | 1 | 0 | 0 | [results.csv](/home/abhi/tt-metal/experiments/global_batch_20261022/results.csv) |
| Original AUTO DP | complete_with_gaps | 70/72 | 69 | 1 | 0 | 0 | [measurements.csv](/home/abhi/tt-metal/experiments/global_batch_auto_20261023/measurements.csv) |
| Original reference DP | complete | 306/306 | 306 | 0 | 0 | 0 | [measurements.csv](/home/abhi/tt-metal/experiments/global_batch_reference_20261023/measurements.csv) |
| Qwen original default sampling | complete | 126/126 | 126 | 0 | 0 | 0 | [measurements.csv](/home/abhi/tt-metal/experiments/qwen_default_sampling_20261026/auto/measurements.csv), [measurements.csv](/home/abhi/tt-metal/experiments/qwen_default_sampling_20261026/reference/measurements.csv) |
| Original long context | complete | 210/210 | 210 | 0 | 0 | 0 | [results.csv](/tmp/tt-metal-long-context-runs/experiments/no_dp_workloads/generated/results.csv) |
| Memory-first | complete | 126/126 | 126 | 0 | 0 | 42 | [results.csv](/home/abhi/tt-metal/experiments/memory_first_20261025/generated/results.csv) |
| Max-TP three models | complete | 126/126 | 126 | 0 | 0 | 63 | [results.csv](/home/abhi/tt-metal/experiments/max_tp_20261026/generated/results.csv) |
| Max-TP Llama 1B | complete | 42/42 | 42 | 0 | 0 | 0 | [results.csv](/home/abhi/tt-metal/experiments/max_tp_20261026/llama1b/generated/results.csv) |
| Gemma memory-first | complete_with_gaps | 42/42 | 12 | 10 | 20 | 0 | [results.csv](/home/abhi/tt-metal/experiments/gemma_memory_first_20261026/generated/results.csv) |
| Gemma long context | paused | 13/57 | 9 | 4 | 0 | 0 | [results.csv](/home/abhi/tt-metal/experiments/gemma_followups_20261026/long_context/results.csv) |
| Gemma DP | paused | 0/33 | 0 | 0 | 0 | 0 | No results yet |
| Qwen revised DP | complete | 126/126 | 126 | 0 | 0 | 0 | [results.csv](/home/abhi/tt-metal/experiments/qwen_sampling_ranking_20261026/generated/dp/results.csv) |
| Qwen revised long context | complete | 105/105 | 105 | 0 | 0 | 0 | [results.csv](/home/abhi/tt-metal/experiments/qwen_sampling_ranking_20261026/generated/long_context/results.csv) |
| Qwen phase calibration | checking_ethernet | 12/105 | 12 | 0 | 0 | 0 | [results.csv](/home/abhi/tt-metal/experiments/qwen_phase_calibrated_20261028/generated/long_context/results.csv) |
| Heuristic follow-ups | queued | 0/63 | 0 | 0 | 0 | 0 | [results.csv](/home/abhi/tt-metal/experiments/heuristic_followups_20261028/generated/results.csv) |

The original AUTO DP suite has two additional deferred IDs without rows (72 planned, 70 recorded). Gemma memory-first includes 20 explicit deferred rows. Gemma long context has 44 unattempted entries; Gemma DP has 33. Heuristic follow-ups have a runner under development but no status/manifest yet at this observation; this is not a live queued suite.

The original Qwen batch-64 retry is halted with cleanup successful; revised Qwen batch-32 retry passed. Retry records are subordinate to their parent suites.

Memory-first reuses 42 observations; three-model max-TP reuses 63. Do not sum these tables as unique fresh hardware measurements.

The combined older-DP export was refreshed from 445 to 556 rows (554 successful, 2 failed). It is a derived subset, not another suite.

Live tmux inspection confirmed `qwen-phase-20261028` running Python. Previously completed suite sessions contained idle shells. The phase-calibration count is provisional and increases during execution.

The completed original long-context evidence was copied into `experiments/long_context_archive_20261028/`: 461 files, each SHA-256 matched to its source. Original locations were preserved.

See [operating checks and retry procedure](../TEST_RUN_TRACKING.md) and [full JSON audit](audit_20261028.json).
