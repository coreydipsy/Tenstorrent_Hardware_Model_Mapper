# Qwen phase calibration validation

Isolated source: /tmp/tt-metal-qwen-phase-calibrated. All seven original workloads, all five variants, three fresh-process repeats (105 runs). Default sampling, DP disabled, full model, performance precision, trace, exact original token prompts. Previous measurements remain separate.

Reuse the established serial hardware lock, idle checks, fresh Ethernet heartbeat, suite-only tensor cache clearing, process and pytest timeouts (30 minutes), three attempts, UMD/Luwen bounded recovery and stop after two exhausted cases. Frozen source/manifest hashes are checked before every run. Require exact workload markers, one passing pytest case, one timing summary, CPU-selected mesh, positive finite timing and correct batch throughput. Keep every raw attempt log and checkpoint canonical CSV/JSONL after each result.

Calibration uses only prior forced B1,D128,S2048/8192 medians. S16384, D32/512 and B4 are held out of parameter fitting. Fresh hardware runs validate repeatability on the same workload family; they do not establish cross-model generalization. The 128-token reference and all decode terms remain unchanged to preserve DP regressions.
