# Unified Analytical D/I/S Cost Model Design

Branch: `data-placement` (integrating the op-level D/I model from `local-cost-model` with the analytical S grid/program selector).

## 1. Architecture & Joint Interface

For any inter-chip configuration $c = (\text{mesh}, \text{attention\_placement}, \text{mlp\_placement})$ and intra-chip policy $p = (R, A, M) \in \{D, I, S\}^3$:

$$T_{\text{joint}}(c, p) = T_{\text{AutoShard}}(c) + \Delta T_{\text{local}}(c, p), \qquad \Delta T_{\text{local}}(c, p) = T_{\text{local}}(c, p) - T_{\text{local}}(c, \text{DDD})$$

Implemented in `models/tt_transformers/tt/auto_shard/cost_model/local_analytical.py` and wired into `joint_selection.py::rank_complete_plans()`:
- `local_operation_shapes(...) -> LocalOperationShapes`: computes actual per-chip padded tensor widths (`ceil_32(dim / m_shards)`, `ceil_32(hidden_dim / i_shards)`, `ceil_32((n_heads + 2*n_kv_heads) * head_dim / i_shards)`), residual fusion / `stack_fractured` axis, gather predicates, and `norm_per_module_residual`. Identical local workloads produce identical predictions across any mesh or weight partition.
- `resolved_execution_mapping_for(...) -> ResolvedExecutionMapping`: bridges the preserved S grid/program selectors (`select_residual_core_grid`, `select_attention_plan`, `select_mlp_plan`) and `width_shard_cost.py` (`residual_grid_cost`, `attention_grid_cost`, `mlp_grid_cost`) into `ResolvedModuleMapping`.
- `estimate_local_cost(local_operation_shapes, tensor_dtypes, hardware_resources, placement_policy, resolved_execution_mapping=None, required_layout_transitions=None, *, allow_unresolved_s=False) -> LocalCostBreakdown`: computes both `T_local(c, p)` and the exact `DDD`-relative delta on identical local shapes.
- Mode switch (`AUTO_SHARD_LOCAL_COST_MODEL`):
  - `unified` (**default**): op-level accounting + `ResolvedExecutionMapping` S bridge + **unfitted** hardware-grounded parameters.
  - `calibrated_di`: op-level accounting + S bridge + separately retained 2-param D/I-calibrated baseline (`HardwareResources.calibrated()`).
  - `legacy`: previous `data-placement` byte selector (`estimate_cost_terms`, retained for comparison).

## 2. Diagnosis of Legacy Always-DDD Bias

The previous selector on `data-placement` (`estimate_cost_terms`) set `local_bytes_per_second == dram_bytes_per_second == 190 GB/s` (using DRAM bandwidth as a proxy for L1 bandwidth) while subtracting `2 * role_bytes` from DRAM (`-2 B / 190e9`) and adding `local_l1_bytes = 2 * role_bytes` divided by `190e9` (`+2 B / 190e9`). Every `I` residency credit canceled identically to zero, leaving non-negative boundary crossings, QKV double-counted DRAM staging (`2 * (dim + qkv_size)`), and positive S roofline deltas vs a 64-core lower bound, causing `DDD` (`0.000 ms`) to rank first for every model.

## 3. Cost Ownership & S Bridge (`ResolvedModuleMapping`)

- **Original AutoShard (`cost_models.py::_regime`)** owns default DRAM compute, DRAM weight loading, baseline decoder dispatch, and cross-chip Ethernet CCL (`ALPHA + BETA`). (`ccl_dram_bytes` is tracked separately in `local_analytical.py` and zero-weighted by default.)
- **Op-level D/I accounting (`_operation_totals`)** owns intra-chip non-CCL activation DRAM vs L1 transfers, `to_memory_config` conversion dispatches, and QKV/wo/residual boundary traffic (including cancelling shared `xqkv_fused` DRAM staging under `qkv_mem="dram"`).
- **S Core Selector (`width_shard_cost` via `ResolvedModuleMapping`)** owns S grid under-utilization / active-core roofline deltas relative to an optimistic 64-core worker bound (`estimated_compute_seconds_delta`), multicast NoC overhead plus S `interleaved <-> width_sharded` redistribution bytes (`estimated_noc_seconds_delta`), and S conversion dispatch counts (`required_layout_conversions`). Setting `conversion_bytes=0.0` suppresses redundant default `r_s`/`a_s`/`m_s` L1 byte moves so S layout exchanges are never double-counted; explicit `required_layout_transitions` also supersedes per-role conversion fields.
- **Unresolved-S guard**: `estimate_local_cost` raises `ValueError` by default if any `S` role lacks resolved execution geometry (`is_role_mapping_resolved`); in `rank_complete_plans(..., allow_unresolved_s=True)`, unresolved `S` roles receive a strictly positive conservative floor so they cannot outrank `DDD` or beneficial D/I plans.

## 4. Hardware Parameters & Provenance

| Variant | `BW_DRAM_act` | `BW_L1_NOC` | `tau_disp` | Provenance |
|---|---:|---:|---:|---|
| **Unified (`unfitted`, default)** | `190.0 GB/s` | `512.0 GB/s` | `3.00 us` | `190 GB/s` WH interleaved DRAM (`tech_reports/LLMs/llms.md` §4.6.1); `512 GB/s = sqrt(64) * 32 B/cycle * 2 @ 1 GHz` WH L1 bisection (`ttnn/core/operation.cpp:29-30`); `3.0 us` midpoint of `[0, 6] us` traced op-to-op gap bound (`llms.md` §4.5.5, sensitivity checked over `0..6 us`). Zero fitting to decoder timings. |
| **Calibrated D/I (comparison baseline)** | `122.4 GB/s` | `1000.0 GB/s` | `2.62 us` | 2-param OLS fit on 7 D/I calibration runs only (`qwen15-1x1/1x2/1x4`, `llama32-1x1/1x4`, `phi35-1x1/1x4`) with fixed `1000 GB/s` nominal L1 NoC. |

Reproducible blind replay script and frozen results: `experiments/placement_throughput/evaluate_unified_dis_replay.py` and `docs/data-placement/results/unified-dis-evaluation-20261208.{json,md}`.
