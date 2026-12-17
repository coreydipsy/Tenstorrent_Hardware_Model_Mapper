# Llama 3.1 8B 1x4 weight-sharding / D-I-S interaction

Queue status: `complete`. Frozen predictions SHA256: `42db2c7b695e99805fb539adb735a871a75ef0591cad9248ff2c9e2aeda7d8ea`.
Numerical admission is separate; timing success does not imply correctness admission.

| MLP weight axes | Policy | Predicted TPOT (ms) | Measured median (ms) | Repetitions | Range (ms) | Status |
|---|---:|---:|---:|---:|---:|---|
| model_axis | IDI | 29.256 | 35.26 | 3 | 0.509999999999998 | passed |
| model_axis | IDS | 28.870 | 34.69 | 3 | 0.6099999999999994 | passed |
| intermediate_axis | IDS | 28.695 | 29.78 | 3 | 0.9400000000000013 | passed |
| intermediate_axis | IDI | 27.394 | 28.09 | 3 | 0.13999999999999702 | passed |
| model_axis | DDD | 29.651 | 36.31 | 3 | 0.75 | passed |
| intermediate_axis | DDD | 27.800 | 29.05 | 3 | 1.0399999999999991 | passed |

## Per-run records

- `rep01-model_axis-IDI`: passed; measured=35.73 ms; mapping=pinned-plan-record-matches; no S program required; log=experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/runs/rep01-model_axis-IDI/attempt-01/queue-runner.log
- `rep01-model_axis-IDS`: passed; measured=34.69 ms; mapping=pinned-plan-and-actual-MLP-S-grid-match; log=experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/runs/rep01-model_axis-IDS/attempt-01/queue-runner.log
- `rep01-intermediate_axis-IDS`: passed; measured=29.75 ms; mapping=pinned-plan-and-actual-MLP-S-grid-match; log=experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/runs/rep01-intermediate_axis-IDS/attempt-01/queue-runner.log
- `rep01-intermediate_axis-IDI`: passed; measured=28.01 ms; mapping=pinned-plan-record-matches; no S program required; log=experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/runs/rep01-intermediate_axis-IDI/attempt-01/queue-runner.log
- `rep01-model_axis-DDD`: passed; measured=36.31 ms; mapping=pinned-plan-record-matches; no S program required; log=experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/runs/rep01-model_axis-DDD/attempt-01/queue-runner.log
- `rep01-intermediate_axis-DDD`: passed; measured=29.71 ms; mapping=pinned-plan-record-matches; no S program required; log=experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/runs/rep01-intermediate_axis-DDD/attempt-01/queue-runner.log
- `rep02-model_axis-IDI`: passed; measured=35.26 ms; mapping=pinned-plan-record-matches; no S program required; log=experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/runs/rep02-model_axis-IDI/attempt-01/queue-runner.log
- `rep02-model_axis-IDS`: passed; measured=35.24 ms; mapping=pinned-plan-and-actual-MLP-S-grid-match; log=experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/runs/rep02-model_axis-IDS/attempt-01/queue-runner.log
- `rep02-model_axis-DDD`: passed; measured=36.79 ms; mapping=pinned-plan-record-matches; no S program required; log=experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/runs/rep02-model_axis-DDD/attempt-01/queue-runner.log
- `rep02-intermediate_axis-IDS`: passed; measured=30.69 ms; mapping=pinned-plan-and-actual-MLP-S-grid-match; log=experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/runs/rep02-intermediate_axis-IDS/attempt-01/queue-runner.log
- `rep02-intermediate_axis-IDI`: passed; measured=28.09 ms; mapping=pinned-plan-record-matches; no S program required; log=experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/runs/rep02-intermediate_axis-IDI/attempt-01/queue-runner.log
- `rep02-intermediate_axis-DDD`: passed; measured=28.67 ms; mapping=pinned-plan-record-matches; no S program required; log=experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/runs/rep02-intermediate_axis-DDD/attempt-01/queue-runner.log
- `rep03-model_axis-IDS`: passed; measured=34.63 ms; mapping=pinned-plan-and-actual-MLP-S-grid-match; log=experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/runs/rep03-model_axis-IDS/attempt-01/queue-runner.log
- `rep03-model_axis-IDI`: passed; measured=35.22 ms; mapping=pinned-plan-record-matches; no S program required; log=experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/runs/rep03-model_axis-IDI/attempt-01/queue-runner.log
- `rep03-model_axis-DDD`: passed; measured=36.04 ms; mapping=pinned-plan-record-matches; no S program required; log=experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/runs/rep03-model_axis-DDD/attempt-01/queue-runner.log
- `rep03-intermediate_axis-IDI`: passed; measured=28.15 ms; mapping=pinned-plan-record-matches; no S program required; log=experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/runs/rep03-intermediate_axis-IDI/attempt-01/queue-runner.log
- `rep03-intermediate_axis-IDS`: passed; measured=29.78 ms; mapping=pinned-plan-and-actual-MLP-S-grid-match; log=experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/runs/rep03-intermediate_axis-IDS/attempt-01/queue-runner.log
- `rep03-intermediate_axis-DDD`: passed; measured=29.05 ms; mapping=pinned-plan-record-matches; no S program required; log=experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/runs/rep03-intermediate_axis-DDD/attempt-01/queue-runner.log
