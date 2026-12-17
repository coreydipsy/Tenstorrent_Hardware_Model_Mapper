# Llama 3.1 8B: attention-partition follow-up (frozen before timing)

## Why this case

The completed Llama 3.1 8B experiment found that model-axis MLP weight
sharding changes the predicted local MLP choice: IDS beats IDI by about
0.387 ms/token, while intermediate-axis MLP sharding favors IDI. The follow-up
holds the model-axis MLP split fixed and changes attention weights from the
previous intermediate-axis split to model-axis sharding. This tests whether
the measured S-over-I MLP effect persists under a different attention
partition.

A current-source host screen found no Qwen2.5-7B 1x4 case where the best S
plan beats the best D/I plan across the four tested attention/MLP weight-axis
pairs. Llama 3.2 1B had one nominal attention-S win of only 1.400 ms across
127 timed steps (0.01094 ms/token, about 0.08% of predicted latency), so it is
not a useful hardware discriminator. Those screens were analytic only and did
not consume hardware time.
The Llama 3.2 1x4 DDD/III/attention-S prediction record is preserved in
[`llama32-1x4-attention-s-predictions-20261208.json`](llama32-1x4-attention-s-predictions-20261208.json)
with its generator `experiments/placement_throughput/freeze_secondary_placement_context.py`.

## Frozen workload and candidates

- Model: Llama 3.1 8B Instruct, checkpoint config SHA256
  `29e4c210b0d6ac178b16b2a255a568bdb23b581e50ca1ef6a6d071dd85704e6e`.
- Mesh: 1x4, batch 1, DP 1; prompt 128, requested generation 128, max sequence
  length 1024; 127 timed decode iterations.
- Attention weights: `(intermediate_axis=None, model_axis=1)`.
- MLP weights: `(intermediate_axis=None, model_axis=1)`.
- Prompt SHA256:
  `0c9e76faf63a4d80fea3a73062617c69c36ab0905dadcef0b666de59065e34da`.
- Analytical predictions are frozen in
  [`llama31-1x4-modelaxis-attention-followup-predictions-20261208.json`](llama31-1x4-modelaxis-attention-followup-predictions-20261208.json),
  SHA256 `75a130ecb83ef2f3726a5291bb0da6f9892a987e109ef5ad32a592dec0a9d0f4`.
- Source commit: `9e4e321215c14aaaa366ac08fe0b16a54b55f6b2`; source-set SHA256
  `8d0e6fc6bc5795f2022e6aae654d1e3b2d82d10333ef4209a568415f2736368a`.

| Policy | Local candidate | Predicted TPOT (ms) | S mapping |
|---|---|---:|---|
| DDD | `r_dram__a_dram__m_dram` | 29.7134 | None |
| IDI | `r_l1__a_dram__m_l1` | 29.5914 | None |
| IDS | `r_l1__a_dram__m_auto` | 29.2048 | MLP storage/compute grid 4x8, 32 active cores; gate block 1, down block 7, output subblock 1 |

Frozen IDS-minus-IDI prediction: **−0.38664 ms/token**. No prediction or cost
parameter will be changed after viewing timing results.

## Hardware preflight

At 13:03 CET, the shared hardware lock was acquired through the repository's
read-only-FD lock helper. `tt-smi -ls` and stock
`test_physical_discovery --gtest_filter=PhysicalDiscovery.PrintHostTopology`
both exited successfully. Their exact outputs are preserved under
`experiments/placement_throughput/results/llama31-1x4-modelaxis-attention-followup-20261208/preflight/`.
No competing decoder or placement worker was active before preflight.

## Measurement and correctness status

The deterministic follow-up queue contains three counterbalanced rounds of
DDD, IDI, and IDS. Every job pins the complete mesh, weight split, local
candidate, and seed, records the selected-plan manifest, and captures actual
MLP program observations. IDS requires all 32 decoder layers to report the
requested 4x8 grid, 32 active cores, expected down/gate block dimensions, and
zero fallback. The underlying run uses the existing locked residency runner
with bounded heartbeat retries and per-job logs.

The performance runner does not calculate PCC/NRMSE or independent-reference
quality metrics. Numerical status is therefore **not measured**; timing or
trace success will not be described as numerical admission. The complete
queue result and raw artifacts will be appended here after execution.

## Measured results

Queue status: `complete`. Predictions SHA256: `75a130ecb83ef2f3726a5291bb0da6f9892a987e109ef5ad32a592dec0a9d0f4`.
Numerical admission was not measured by this performance runner.

| Policy | Predicted ms/token | Measured median | Repetitions | Range | Improvement vs DDD |
|---|---:|---:|---:|---:|---:|
| DDD | 29.713 | 35.70 | 3 | 0.52 | 0.00% |
| IDI | 29.591 | 34.48 | 3 | 0.64 | 3.42% |
| IDS | 29.205 | 33.83 | 3 | 1.69 | 5.24% |

Median IDS minus IDI: `-0.650 ms/token` (paired median `-0.720`, paired mean `-0.100`).
Predicted order: `IDS, IDI, DDD`. Measured median order: `IDS, IDI, DDD`.

## Paired S versus I rounds

| Round | IDS minus IDI (ms/token) |
|---:|---:|
| 1 | -0.720 |
| 2 | +1.340 |
| 3 | -0.920 |

The median ordering matches the frozen prediction, but the paired differences change sign and the IDS run range is larger than the median S/I gap. The three repetitions therefore do not establish a reliable S-over-I speedup for this attention weight split. The P0 result remains the stronger evidence: MLP weight partition changes the measured S/I direction.

Every IDS run matched the frozen MLP 4x8 grid, 32 active cores, gate/down block settings, all 32 decoder layers, and zero fallback. Full observations are preserved in `queue-state.json`; this compact summary omits them.

The predicted absolute latency is low by roughly 16–20% across these candidates. This is recorded without refitting. The ranking result and absolute-cost error are distinct findings.

## Predicted cost breakdown for IDS

For this fixed 1x4 cross-chip partition, the per-chip MLP shape is
`in=1024, hidden=14336, dense/out=1024`, with 32 layers and batch 1. The
resolved S mapping is a 4x8 grid with 32 active cores, gate block 1, down block
7, and output subblock 1. The analytical model predicts a local width-shard
cost of 1.009 s over the timed decode window versus 1.172 s for its L1
interleaved reference, a −0.163 s S-local delta. Its full local correction is
−0.0646 s relative to the all-DRAM baseline after including transitions and
dispatches; the predicted complete-plan difference IDS−IDI is −0.0491 s over
127 timed steps.

The model's local traffic deltas for IDS versus its all-DRAM local baseline are
−15.10 GB DRAM activation traffic, −9.90 GB CCL DRAM traffic, and +25.29 GB
L1-NoC traffic. It adds 28,448 dispatch operations (+85.34 ms in the analytical
dispatch term) and predicts −163.03 ms from width-shard communication. Compute
delta is zero in this comparison. These terms explain the model's predicted
ranking; they do not prove the traffic is measured, and the large absolute
latency underprediction remains unresolved.

The repeated data does not show a reliable performance advantage under this
attention split: paired IDS−IDI values have both signs, and the IDS range
(1.69 ms/token) is larger than its median gap to IDI (0.65 ms/token). The
median order agrees with the frozen prediction, but this three-round result is
not strong enough to claim a stable crossover here.

## Post-run health

After the queue released the shared lock and devices, `tt-smi -ls` and the stock
physical topology discovery test both passed again at 13:15 CET. The postflight
outputs are preserved under
`experiments/placement_throughput/results/llama31-1x4-modelaxis-attention-followup-20261208/postflight/`.
No device reset or recovery was needed.
