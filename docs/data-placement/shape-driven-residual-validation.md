# Shape-driven residual validation

The auto policy chooses the largest legal grid after observing the padded local
tensor shape and the device's physical worker grid. This is a deterministic
feasibility heuristic, not a performance ranking: all legal grids remain
available through `legal_residual_core_grids` for future cost-model selection.
The conservative estimate is two simultaneous BF16 residual tensors plus the
optional workspace argument; TTNN remains authoritative for allocation and
circular-buffer resources.

## Hardware results

All runs used the DRAM baseline and the auto residual candidate with attention
and MLP left in DRAM. Eager and trace were both run with the same prompt and
the requested residual L1 width-sharded layout.

| Model / mesh | Local padded shape | Physical worker grid | Legal grids (largest first) | Selected | Estimate / capacity | Result |
|---|---:|---:|---|---|---:|---|
| Qwen2.5-1.5B / 1x4 | `(32, 1536)` | `(8, 6)` | `(8,6), (8,3), (6,4), (4,6), (8,2), (4,4), (6,2), (4,3), (3,4), (2,6), (8,1), (4,2), (2,4), (6,1), (3,2), (2,3), (1,6), (4,1), (2,2), (1,4), (3,1), (1,3), (2,1), (1,2), (1,1)` | `(8,6)` | 4,096 / 1,465,568 bytes/core | Strict eager+trace pass; all 28 layers observed in L1 |
| Llama 3.1-8B / 1x1 | `(32, 4096)` | `(8, 8)` | `(8,8), (8,4), (4,8), (8,2), (4,4), (2,8), (8,1), (4,2), (2,4), (1,8), (4,1), (2,2), (1,4), (2,1), (1,2), (1,1)` | `(8,8)` | 4,096 / 1,465,568 bytes/core | Strict eager+trace pass; all 32 layers observed in L1 |
| Llama 3.1-8B / 1x4 | `(32, 4096)` | `(8, 8)` | `(8,8), (8,4), (4,8), (8,2), (4,4), (2,8), (8,1), (4,2), (2,4), (1,8), (4,1), (2,2), (1,4), (2,1), (1,2), (1,1)` | `(8,8)` | 4,096 / 1,465,568 bytes/core | Strict eager+trace pass; all 32 layers observed in L1 |
| Llama 3.1-8B / 2x2 | unavailable | unavailable | not evaluated | not selected | unavailable | Blocked before model execution by ETH heartbeat failure during device discovery |

The Qwen 1x4 observation is important: the advertised worker grid in the
identity is `(8,8)`, but the actual TTNN memory configuration used `(8,6)`.
The auto path derives its choice from the opened device's
`compute_with_storage_grid_size`, so the observed shard configuration is the
authoritative result.

## Comparison with fixed grids

The previously hardcoded 2/4/8-core residual configurations remain available
and were not removed. For the validated Llama 1x4 and 1x1 shapes, the auto
heuristic selected 8x8, while a 2- or 4-core width layout would consume 4x or
2x more residual bytes per core respectively. The auto runs passed the strict
eager/trace gates; this does not prove that every fixed grid fails, only that
the shape/capacity selector avoids making a fixed low-core choice when a larger
legal grid is available.

## 2x2 follow-up

The 2x2 study was stopped after the baseline failed the ETH core heartbeat
check (`ASIC 9957417118`, post code `2040000`) in TTNN topology discovery.
Because no baseline execution occurred, this cell provides no evidence about
residual feasibility. It must be retried only after the hardware health issue
is cleared; the failure is not attributed to the auto-grid implementation.

The initial 1x1 attempt also exposed a separate software issue: the analytical
cost model queried TTNN's multi-chip fabric routing map on a single-chip mesh
and received `IndexError: map::at`. Single-chip meshes now use a zero-link
fabric report, preserving the analytical no-communication fallback. The
subsequent Llama 1x1 study passed.
