# Combined Llama 3.1 8B 1x4 weight/local-placement interaction

Frozen prediction SHA256: `42db2c7b695e99805fb539adb735a871a75ef0591cad9248ff2c9e2aeda7d8ea`. All results are performance-only; numerical admission remains separate.

| MLP weight split | Policy | Predicted TPOT (ms) | Measured median (ms) | n | Range (ms) |
|---|---:|---:|---:|---:|---:|
| model_axis | DDD | 29.651 | 36.31 | 3 | 0.75 |
| model_axis | IDI | 29.256 | 35.26 | 5 | 1.69 |
| model_axis | IDS | 28.870 | 34.63 | 5 | 0.76 |
| intermediate_axis | DDD | 27.800 | 29.05 | 3 | 1.04 |
| intermediate_axis | IDI | 27.394 | 28.09 | 3 | 0.14 |
| intermediate_axis | IDS | 28.695 | 29.78 | 3 | 0.94 |

## Paired S-minus-I differences

- `intermediate_axis`: n=3; IDS−IDI per round = [1.74, 2.60, 1.63] ms; mean=1.990 ms; median=1.740 ms.
- `model_axis`: n=5; IDS−IDI per round = [-1.04, -0.02, -0.59, -1.83, -0.18] ms; mean=-0.732 ms; median=-0.590 ms.

## Interpretation

The frozen crossover direction was observed: IDS is slower under intermediate-axis MLP sharding and faster under model-axis sharding. The model-axis median benefit is small and should be treated as directional evidence, not a production-quality guarantee. No timing data were used to alter predictions.

The frozen architecture model assumes BF8_B for all streamed matrices, while runtime logs show BFLOAT4_B gate/up W1/W3 and BFLOAT8_B down W2/attention. Numerical correctness remains pending separate PCC/NRMSE and eager/trace validation.
