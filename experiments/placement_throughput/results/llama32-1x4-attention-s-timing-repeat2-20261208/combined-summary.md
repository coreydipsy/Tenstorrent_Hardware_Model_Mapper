# Llama 3.2 1B: targeted attention width-sharding comparison

Frozen prediction SHA256: `2d5bd4dabe5543675907bd95137d096691b29c109cfbdf7af41f41ddead841f3`. All timing blocks passed: `{'llama32-1x4-attention-s-timing-20261208': 'passed', 'llama32-1x4-attention-s-timing-repeat-20261208': 'passed', 'llama32-1x4-attention-s-timing-repeat2-20261208': 'passed'}`.
Workload: 1x4, batch=DP=1, prompt=128, requested generation=128 (127 timed decode steps), max sequence=1024; attention and MLP weight axes `(None, 1)`. This is a fixed-plan local-placement comparison, not a global mesh-selection claim.

| Policy | Predicted ms/token | Measured median | n | Range | SD | Improvement vs DDD |
|---|---:|---:|---:|---:|---:|---:|
| DDD | 13.6753 | 14.01 | 9 | 2.41 | 0.76 | +0.00% |
| III | 13.6617 | 13.61 | 9 | 0.34 | 0.11 | +2.86% |
| I-S-I | 13.6507 | 13.43 | 9 | 2.51 | 0.82 | +4.14% |

Frozen predicted order: `I-S-I, III, DDD`. Measured median order: `I-S-I, III, DDD`; median-ranking Spearman rho `1.00`.
Median S-minus-I is `-0.18 ms/token` (+1.32% S improvement over I). The paired S-minus-I values have median `-0.14` ms and SD `0.84` ms: `+2.22, -0.35, -0.18, -0.14, +0.64, -0.42, -0.38, +0.22, +0.57`.

This is a performance-only secondary check. The S candidate matched the requested 4x4 grid with 16 active cores and zero fallback on all 9 runs. The separate P128 eager/trace admission passed its DRAM-snapshot comparison (PCC minimum 1.0, NRMSE maximum 0.0); independent-reference quality is not established.

The predicted S-over-I edge is about 0.011 ms/token, whereas run variability is much larger and paired differences change sign. Treat the median ordering as inconclusive evidence, not a reliable S speedup. The study does show the attention-S path executes as requested on this fixed plan.

Raw logs, exact targets, per-run predictions and S program observations are retained beside this report. `combined-summary.json` and `combined-runs.csv` contain the machine-readable aggregation.
