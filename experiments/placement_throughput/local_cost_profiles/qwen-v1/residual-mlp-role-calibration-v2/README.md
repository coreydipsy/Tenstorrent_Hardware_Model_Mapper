# Residual and MLP role calibration v2

This is a compact record of the 2026-12-01 1x4 hardware study. It contains
the frozen workload/source manifest, per-cell summaries, completion status,
and a diagnostic fit. All 80 runs passed.

The fit is **not validated** and is **not runtime eligible**. It uses 12
whole-decoder paired median deltas and three activation-byte features. Its
coefficients are exploratory; they do not isolate physical transfer or kernel
costs. The runtime profile was not changed by this study.

The raw attempt logs, per-run predictions and prompt token copies remain in
the ignored directory:
`experiments/placement_throughput/generated/local-cost-role-calibration-v2-qwen-20261201/`.
The study controller is
`experiments/placement_throughput/run_local_cost_role_matrix.py`.
