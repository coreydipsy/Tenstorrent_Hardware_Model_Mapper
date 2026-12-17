# Qwen2.5-7B 1×4 baseline trace failure

The four-chip 1×4 probe and seven DRAM-baseline token trajectories completed.
The first 128-token DRAM-baseline eager run passed, but its trace run was
rejected at `logits/128`: PCC **0.1953469813**, NRMSE **1.1279282787**, with
`strict_passed: false`. The admission manifest is incomplete. No L1 candidate
ran, and no latency collection, fit, validation, or smoke test occurred.

The same Qwen2.5-7B baseline trace metrics were recorded in the earlier
`experiments/placement_throughput/multi_chip_results/wide-model-blockers/summary.json`.
This failure therefore predates the direct-L1 admission attempt. It is a
baseline blocker, not evidence about direct-L1 quality or cost-model accuracy.
The unattended supervisor stopped as designed, and it did not launch the
planned Qwen2.5-1.5B paired repeat. Numerical thresholds were unchanged.

The [compact archive](direct-l1-qwen7-1x4-baseline-trace-failure-20261127.tar.gz)
contains the probe, manifest, admission status, run specs/results/states, and
failed trace log. It excludes checkpoint weights, converted weights, and
correctness tensors. SHA-256:
`c7c570fb6fa5519debd83b76da325fe30007fbb92d40ed0f14bc0267f103f657`.
