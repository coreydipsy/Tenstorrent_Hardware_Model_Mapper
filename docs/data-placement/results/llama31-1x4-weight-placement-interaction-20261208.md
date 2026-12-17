# Llama 3.1 8B: weight-sharding and local-placement interaction

**Status: frozen predictions and the first targeted hardware comparison are complete.**

- Analytical source commit: `a03d5c19dd930c4f2d47a684be417b3a053d3dfb`
- Frozen predictions SHA256: `42db2c7b695e99805fb539adb735a871a75ef0591cad9248ff2c9e2aeda7d8ea`
- Source-set SHA256: `ba7f8f3db44c42f2083a523b4fde4248fedcfcc9a462219125eadf8d730b819a`
- Workload: batch 1, DP 1, 1×4, prompt 128, requested generation 128, 127 timed decode iterations after excluding iteration zero, max sequence 1024.
- Attention weights: `(intermediate_axis=1, model_axis=None)` in all cases.
- MLP weights: intermediate split `(1, None)` or model split `(None, 1)`.
- Local policies: DDD, IDI, IDS. These are pinned-plan predictions; no configuration is forced to win.
- Prediction uses the existing unfitted analytical model. It has not been adjusted using decoder timings.

## Frozen predicted latency

| MLP weight split | Local policy | Predicted TPOT (ms) | Change from same-split DDD |
|---|---:|---:|---:|
| model_axis | DDD | 29.651 | +0.000 ms (+0.00%) |
| model_axis | IDI | 29.256 | -0.395 ms (-1.33%) |
| model_axis | IDS | 28.870 | -0.782 ms (-2.64%) |
| intermediate_axis | DDD | 27.800 | +0.000 ms (+0.00%) |
| intermediate_axis | IDI | 27.394 | -0.405 ms (-1.46%) |
| intermediate_axis | IDS | 28.695 | +0.896 ms (+3.22%) |

The predicted crossover is specific and falsifiable: under `(None, 1)`, IDS is predicted to beat IDI by 0.387 ms/token; under `(1, None)`, IDI is predicted to beat IDS. This only tests whether the MLP weight partition changes the relative local-placement result; it does not assert that either weight split is globally optimal.

## Predicted architectural factors

| MLP weight split | Per-chip local MLP input / hidden / dense width | IDS storage and compute grid | Active compute cores | S program choice |
|---|---:|---:|---:|---|
| intermediate_axis | 4096 / 3584 / 4096 | [4, 4] | 16 | {'down_block_w': 7, 'gate_block_w': 8, 'out_subblock_w': 1} |
| model_axis | 1024 / 14336 / 1024 | [4, 8] | 32 | {'down_block_w': 7, 'gate_block_w': 1, 'out_subblock_w': 1} |

Across both MLP partitions, the first-order BF8_B estimate is **1.854 GB of local weight reads per chip per decode token** (58.0 MB per layer); activation placement does not change this weight-byte estimate. This shared weight stream is expected to remain a major batch-one decode cost.

| MLP weight split | Predicted per-layer MLP collective | Bytes per layer/token | Cost per layer/token | IDS minus IDI S-NoC term over 127 timed steps | IDS extra dispatch over 127 steps |
|---|---|---:|---:|---:|---:|
| intermediate_axis | row_all_reduce | 12288 | 51.65 µs | 57.108 ms | 16256 ops / 48.768 ms |
| model_axis | column_all_reduce | 86016 | 109.52 µs | -163.033 ms | 24384 ops / 73.152 ms |

### Assumptions and limits

- Weight traffic assumes each layer’s locally sharded BF8_B matrices stream once per decode iteration; norm vectors, cache effects, and allocator effects are excluded.
- Hardware bandwidth, dispatch, and grid constants are the unfitted values recorded in the JSON manifest.
- The prediction is an architecture-level estimate, not a measured result. The actual S program, fallback status, measured TPOT, numerical gate, and timing variability will be recorded independently.
- Existing 1×4 repeats are not reused: their generation length was 200 or their MLP weight placement did not match the two target cases.

The complete per-case shapes, grids, traffic, projection, conversion, and cost-term records are in the adjacent machine-readable JSON.

## Measured result: first three repetitions

All 18 timed runs completed successfully: three repetitions for each of the six weight-split/policy pairs. Every run used the pinned 1×4 plan. All IDS runs matched the predicted MLP storage/compute grid and explicit program configuration, with zero fallback. Numerical metrics were not collected by this performance harness and remain **pending separate validation**; execution/timing success does not imply numerical admission.

| MLP weight split | Policy | Predicted TPOT (ms) | Measured median (ms) | n | Run range (ms) | Measured change vs same-split DDD |
|---|---:|---:|---:|---:|---:|---|
| model_axis | DDD | 29.651 | 36.31 | 3 | 0.75 | baseline |
| model_axis | IDI | 29.256 | 35.26 | 5 | 1.69 | 2.89% faster |
| model_axis | IDS | 28.870 | 34.63 | 5 | 0.76 | 4.63% faster |
| intermediate_axis | DDD | 27.800 | 29.05 | 3 | 1.04 | baseline |
| intermediate_axis | IDI | 27.394 | 28.09 | 3 | 0.14 | 3.30% faster |
| intermediate_axis | IDS | 28.695 | 29.78 | 3 | 0.94 | 2.51% slower |

The predicted **crossover direction is observed**. With model-axis MLP weights, IDS is 0.63 ms/token (1.79%) faster than IDI by the medians; the model predicted a 0.387 ms/token advantage. Five counterbalanced within-round IDS-minus-IDI differences were −1.04, −0.02, −0.59, −1.83 and −0.18 ms. All favor IDS, although one is nearly tied and the across-run ranges overlap (IDI 1.69 ms, IDS 0.76 ms). This is consistent directional evidence for a small benefit, not a guarantee of a large or universally distinguishable speedup. With intermediate-axis MLP weights, IDS is 1.69 ms/token (6.02%) slower than IDI by the medians; the model predicted IDS to be 1.301 ms/token (4.75%) slower. The three timing ranges for intermediate-axis IDI and IDS do not overlap, and the slowdown direction is consistent in every round.

This controlled result shows that the MLP weight partition can change which local activation policy is preferable, without claiming either weight partition is globally optimal. The absolute predictions under model-axis sharding underestimate measured latency by roughly 6–7 ms/token, but the measured policy ordering and crossover direction match the frozen model. No coefficients were refit. The consolidated statistics and all paired deltas are in `experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/combined-summary.json` and `.md`; the four supplemental runs are preserved under `llama31-1x4-weight-placement-modelaxis-followup-20261208/`.

### Observed width-sharded execution

The three model-axis IDS runs used grid `[4,8]` (32 active cores); all three intermediate-axis IDS runs used `[4,4]` (16 active cores). Observations report `explicit_program_config` and zero fallback throughout. For model-axis weights, the observed down program uses `in0_block_w=7`, `per_core_N=14`, and gate/up uses `in0_block_w=1`, `per_core_N=1`. For intermediate-axis weights, down uses `in0_block_w=7`, `per_core_N=8`, and gate/up uses `in0_block_w=8`, `per_core_N=7`. Both use `out_subblock_h=out_subblock_w=1` and `mcast_in0=true`. The detailed per-layer observations are in `experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/queue-state.json`.

### Interpretation limits

- The analytical traffic table assumes BF8_B for the local weights, while the runtime logs show BFLOAT4_B gate/up W1/W3 weights and BFLOAT8_B down W2/attention weights. Treat the frozen byte estimate as a simplifying model assumption; do not silently relabel it as observed traffic or revise the frozen prediction after seeing the timings.
- The model-axis S benefit remains small (1.79% by medians) compared with across-run spread. Five paired rounds all favor IDS, but one is nearly zero; present the effect as a consistent directional result with limited precision.
- The runner's `numerical_status` is `separate-validation-pending` for every row. Numerical correctness remains an open follow-up with the existing PCC/NRMSE and eager/trace gates.
- Machine-readable aggregate results, exact per-run targets, mappings, S program observations, and logs are under `experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/`.
