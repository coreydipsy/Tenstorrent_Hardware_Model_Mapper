# Weight sharding and local activation placement: targeted case studies

**Purpose.** Test the frozen analytical hypothesis that inter-chip MLP weight partitioning changes when width-sharded L1 activation placement (S) is preferable to L1-interleaved placement (I). This is a fixed-plan local-placement study; it does not claim that the tested weight partitions are globally optimal.

No analytical coefficients or execution mappings were changed after predictions were frozen. Decoder timings were used only for evaluation, not fitting. Full per-run records and the pre-existing detailed reports are linked below.

## Main controlled case: Llama 3.1 8B, 1x4

Workload: batch=DP=1, prompt=128, requested generation=128 (127 timed decode steps), max sequence=1024. Attention weights use `(intermediate_axis=1, model_axis=None)` in both groups. The controlled variable is MLP weight placement. Each group compares DDD, IDI, and IDS under the same cross-chip partition.

| MLP weight axes | Local policy | Frozen predicted ms/token | Measured median ms/token | n | Range ms | Measured S-minus-I |
|---|---|---:|---:|---:|---:|---:|
| intermediate `(1, None)` | IDI | 27.394 | 28.09 | 3 | 0.14 | — |
| intermediate `(1, None)` | IDS | 28.695 | 29.78 | 3 | 0.94 | **+1.69 ms (+6.02% slower)** |
| model `(None, 1)` | IDI | 29.256 | 35.26 | 5 | 1.69 | — |
| model `(None, 1)` | IDS | 28.870 | 34.63 | 5 | 0.76 | **−0.63 ms (1.79% faster)** |

The predicted direction reverses with the MLP weight partition, and the measured median direction also reverses. For model-axis MLP sharding, all five counterbalanced IDS-minus-IDI pairs were negative (`−1.04, −0.02, −0.59, −1.83, −0.18 ms`). For intermediate-axis sharding, IDS was slower in all three measured rounds and its timing range did not overlap IDI's. This is the strongest evidence so far that cross-chip partitioning can change the preferable intra-chip mapping. The model-axis S gain is modest relative to run spread, so report it as consistent directional evidence rather than a universal or large speedup.

### Why the frozen model predicts the crossover

| MLP weight axes | Per-chip local MLP `(input, hidden, dense)` | IDS grid / active cores | Collective and bytes per layer/token | Frozen S-vs-I terms over 127 steps |
|---|---|---|---|---|
| intermediate `(1, None)` | `(4096, 3584, 4096)` | `4x4 / 16` | row all-reduce, 12,288 B, modeled 51.65 µs/layer/token | S-NoC term **+57.108 ms**; added dispatch **+48.768 ms** |
| model `(None, 1)` | `(1024, 14336, 1024)` | `4x8 / 32` | column all-reduce, 86,016 B, modeled 109.52 µs/layer/token | S-NoC term **−163.033 ms**; added dispatch **+73.152 ms** |

With model-axis partitioning, the MLP input width per chip shrinks while the intermediate width remains large. The frozen model estimates that width sharding's reduced NoC cost outweighs its additional dispatch. With intermediate-axis partitioning, the model selects a smaller 4x4 grid and estimates that communication savings do not compensate for dispatch overhead. These are analytical traffic and cost terms, not hardware counter measurements. The model estimates about 1.854 GB of local MLP weight reads per chip per decode token (58 MB/layer); it assumes BF8_B, while runtime logs show BFLOAT4_B for W1/W3 and BFLOAT8_B for W2. Keep that mismatch visible as a modeling limitation.

The original detailed report contains the DDD comparison, full predicted plan, measured ranges, and per-layer program observations: [Llama 3.1 weight-placement interaction](llama31-1x4-weight-placement-interaction-20261208.md). Its frozen prediction manifest SHA256 is `42db2c7b695e99805fb539adb735a871a75ef0591cad9248ff2c9e2aeda7d8ea`.

## Llama 3.1 attention-partition follow-up

Attention and MLP weights were both model-axis partitioned `(None, 1)`, with DDD/IDI/IDS, three counterbalanced rounds. Frozen IDS-minus-IDI was `−0.387 ms/token`; measured medians were 33.83 versus 34.48 ms/token, but paired deltas were `−0.72, +1.34, −0.92 ms`. The signs vary and IDS's 1.69 ms range exceeds the median gap. This does **not** establish an attention-partition crossover. Every S run observed the requested MLP 4x8/32-core program on all 32 layers with zero fallback. Numerical metrics were not collected. See [the full follow-up report](llama31-1x4-modelaxis-attention-followup-20261208.md); frozen prediction SHA256 `75a130ecb83ef2f3726a5291bb0da6f9892a987e109ef5ad32a592dec0a9d0f4`.

## Transfer check: Llama 3.2 1B attention-S, 1x4

This targeted secondary case used attention/MLP weight axes `(None, 1)` and compared DDD, III, and I-S-I (`r_l1__a_auto__m_l1`) at the same batch, prompt, generation, and max-sequence lengths. Three counterbalanced blocks produced nine measurements per policy.

| Policy | Frozen predicted ms/token | Measured median ms/token | n | Range ms | SD ms | Descriptive improvement vs DDD |
|---|---:|---:|---:|---:|---:|---:|
| DDD | 13.6753 | 14.01 | 9 | 2.41 | 0.76 | baseline |
| III | 13.6617 | 13.61 | 9 | 0.34 | 0.11 | 2.86% |
| I-S-I | 13.6507 | 13.43 | 9 | 2.51 | 0.82 | 4.14% |

The predicted median order matches the measured medians (Spearman rho 1.0), but the predicted S-over-I edge is only 0.01094 ms/token (~0.08%). Measured S-minus-I median is −0.18 ms/token, while the paired-difference SD is 0.84 ms and the nine paired signs are mixed (five negative, four positive). DDD and S also have large ranges. Therefore this is **inconclusive about a real S speedup** despite the lower S median; the median ranking statistic alone overstates the evidence.

The exact S mapping was observed in all nine runs: 4x4 grid, 16 active cores, 16 attention observations/run, and zero fallback (144 observations total). A separate P128 eager/trace admission passed exact DRAM-snapshot comparison (eager: 579 samples, PCC min 1.0/NRMSE max 0; trace: 387 samples, PCC min 1.0/NRMSE max 0). This establishes agreement with that comparator for this case, not independent-reference quality and not that DRAM is ground truth.

The frozen manifest SHA256 is `2d5bd4dabe5543675907bd95137d096691b29c109cfbdf7af41f41ddead841f3`. Machine-readable metrics and CSV are in `experiments/placement_throughput/results/llama32-1x4-attention-s-timing-repeat2-20261208/combined-summary.json` and `combined-runs.csv`; all nine logs and program observations remain in the three queue directories.

## Conclusions and limits

- The main Llama 3.1 8B experiment supports a real architectural interaction: MLP weight sharding changes per-chip MLP dimensions, feasible grid, collective behavior, and measured S-vs-I direction. Model-axis MLP sharding is the promising case; intermediate-axis MLP sharding favors I.
- The extra Llama 3.1 attention-partition case did not provide a reliable S-over-I result. The Llama 3.2 1B attention-S transfer run proved the mapping executes as requested, but its small predicted edge cannot be distinguished from observed timing variability.
- Qwen2.5-7B was not timed for S: the host-only analytical screen found no compelling S-favorable pair (best S plan remained about 44.5 ms slower over the 127-step window than the best D/I plan). This avoids spending hardware time on a weak hypothesis; it is not evidence that S is unsupported.
- The current evidence is limited to fixed 1x4, batch-one, DP-one decode contexts. It does not establish a global mesh/weight-shard change, broad model generality, or production numerical admission for the Llama 3.1 IDS cases. Numerical correctness remains separate where no metrics were collected.
- No coefficients were fitted or changed. The analytical model correctly predicted the main crossover direction, but absolute latency errors, the simplified weight-precision assumption, and the weak secondary ranking remain open model limitations.

Hardware `tt-smi` and stock topology discovery passed before/after the Llama 3.2 timing blocks. The complete experiment commands, targets, prediction manifests, raw logs, and retry records are retained under `experiments/placement_throughput/results/`.
