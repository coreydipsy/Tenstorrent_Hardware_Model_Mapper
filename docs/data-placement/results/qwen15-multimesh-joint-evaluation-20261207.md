# Qwen2.5-1.5B Multi-Mesh Joint vs. Sequential Evaluation (2026-12-07)

Scope: batch=1, DP=1, 200 traced decode steps, host sampling.
- `1x1`: `experiments/placement_throughput/block_hardware_results/qwen15-1x1-27way-20261207` (27 basic candidates × 2 prompt lengths [128, 2048] × 3 reps).
- `1x2`: `experiments/placement_throughput/results/qwen15-1x2-residency-repeats-20261207-v1` (5 candidates × 3 reps, prompt=128, max_seq_len=1024, `attn=(1, None), mlp=(1, None)` — 15/15 passed).
- `1x4`: `experiments/placement_throughput/results/qwen15-1x4-residency-repeats-20261207-v1` (11 strictly-admitted candidates from `qwen15-1x4-joint-20261207-v1` × 3 reps, prompt=128, max_seq_len=1024, `attn=(None, 1), mlp=(1, None)` — 33/33 passed).
- `2x2`: `experiments/placement_throughput/results/qwen15-2x2-residency-repeats-20261207-v1` (9 candidates × 3 reps, prompt=128, max_seq_len=1024, `attn=(0, None), mlp=(0, None)` — 27/27 passed).

## Per-mesh local placement results

| Mesh | Weight placement (`attn` / `mlp`) | All-DRAM TPOT | Analytical local pick | Picked TPOT | Measured winner | Winner TPOT | Local regret | Speedup vs mesh DRAM |
|---|---|---:|---|---:|---|---:|---:|---:|
| `1x1` | `(None, None)` / `(None, None)` | 17.345 ms | `r_l1__a_dram__m_l1` | 16.895 ms | `r_auto__a_dram__m_l1` | 16.815 ms | 0.48% | +3.06% |
| `1x2` | `(1, None)` / `(1, None)` | 16.060 ms | `r_l1__a_dram__m_l1` | 15.540 ms | `r_l1__a_dram__m_l1` | 15.540 ms | 0.00% | +3.24% |
| `1x4` | `(None, 1)` / `(1, None)` | 16.530 ms | `r_l1__a_dram__m_l1` | 16.220 ms | `r_l1__a_dram__m_l1` | 16.220 ms | 0.00% | +1.88% |
| `2x2` | `(0, None)` / `(0, None)` | 17.540 ms | `r_l1__a_dram__m_l1` | 17.070 ms | `r_l1__a_dram__m_l1` | 17.070 ms | 0.00% | +2.68% |

## End-to-end selector comparison across all 4 meshes

| Strategy | Selected mesh | Selected weights (`attn` / `mlp`) | Selected local placement | Measured TPOT | Global regret vs Oracle | Speedup vs Original |
|---|---|---|---|---:|---:|---:|
| Original Auto-Shard (`DRAM`) | `1x1` | `(None, None)` / `(None, None)` | `r_dram__a_dram__m_dram` | 17.345 ms | 11.62% | 0.00% |
| Sequential (`mesh-first -> local`) | `1x1` | `(None, None)` / `(None, None)` | `r_l1__a_dram__m_l1` | 16.895 ms | 8.72% | +2.59% |
| Joint (`mesh + weight + local`) | `1x1` | `(None, None)` / `(None, None)` | `r_l1__a_dram__m_l1` | 16.895 ms | 8.72% | +2.59% |
| Measured Oracle | `1x2` | `(1, None)` / `(1, None)` | `r_l1__a_dram__m_l1` | 15.540 ms | 0.00% | +10.41% |

## Key takeaway

1. Within every mesh (`1x1`, `1x2`, `1x4`, `2x2`), local placement achieves **+1.88% to +3.24%** speedup over all-DRAM, and the analytical local ranker achieves **0.00% regret** on `1x2`, `1x4`, and `2x2` (`0.48%` on `1x1`).
2. Across meshes, both Sequential and Joint currently stay on `1x1` (`16.895 ms`) because the cross-chip `mesh_selection` analytical baseline predicts `1x1` (`2214.6 ms` over 200 steps) faster than `1x2` (`2506.4 ms`) and `1x4` (`2380.4 ms`), whereas measured hardware decode is fastest on `1x2` (`15.540 ms`, `10.41%` faster than Original Auto-Shard `17.345 ms`).
