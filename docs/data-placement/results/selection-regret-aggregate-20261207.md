# Selection-regret aggregate (2026-12-07)

This aggregate covers only completed measured cells. It does not impute
multi-chip cells blocked by the stock fabric control-plane failure.

| Study | Cells | Mean selector regret | Mean speedup vs DRAM | Mean Spearman | Top-1 | Top-3 | Mean spread |
|---|---:|---:|---:|---:|---:|---:|---:|
| Eight-way residency | 10 | 0.93% | 2.62% | 0.433 | 20% | 80% | 3.50% |
| 27-way placement | 5 | 0.30% | 3.17% | 0.549 | 40% | 100% | 61.32% |

The 27-way selector beats the always-DRAM baseline on average regret (0.30%
versus 3.28%) and the random eligible baseline (21.49%), while preserving the
large 61.32% mean candidate spread. This supports meaningful selection value,
but it is not evidence that the five completed 1x1 cells generalize to the
blocked 1x4/2x2 meshes.
