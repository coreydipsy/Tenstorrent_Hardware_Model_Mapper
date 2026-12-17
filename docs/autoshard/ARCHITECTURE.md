# AutoShard System Architecture

AutoShard jointly optimizes **inter-chip** tensor/data parallelism and **intra-chip** activation memory placement (`DRAM` interleaved, `L1` interleaved, and `L1` width-sharded) for LLM decode on Tenstorrent Wormhole meshes.

```
  Model + Workload + Mesh Topology
                 │
                 ▼
  ┌─────────────────────────────────────────┐
  │  1. Inter-Chip Candidate Generation     │  mesh_selection.py, sharding.py
  │     Meshes: 1x1, 1x2, 1x4, 2x2          │
  │     TP/DP splits + Attn/MLP weight axes │
  └──────────────┬──────────────────────────┘
                 │  Feasible (mesh, attn, mlp) plans
                 ▼
  ┌─────────────────────────────────────────┐
  │  2. Intra-Chip Local Placement (27-way) │  local_analytical.py, act_layout.py
  │     Residual × Attention × MLP ∈ {D,I,S}│  block_execution.py, width_shard_cost.py
  │     Grid, L1 capacity, NoC, dispatch    │
  └──────────────┬──────────────────────────┘
                 │  CompleteExecutionPlan = T_inter(DDD) + ΔT_local
                 ▼
  ┌─────────────────────────────────────────┐
  │  3. Joint Plan Ranking & Runtime Pinning│  joint_selection.py (rank_complete_plans)
  │     Lower to attention/mlp/decoder/ccl  │  model_auto_shard.py, decoder_auto_shard.py
  └─────────────────────────────────────────┘
```

---

## 1. Inter-Chip Optimization

Implemented in [`models/tt_transformers/tt/auto_shard/cost_model/`](../../models/tt_transformers/tt/auto_shard/cost_model/):
- **Descriptors:** [`workload.py`](../../models/tt_transformers/tt/auto_shard/cost_model/workload.py) (`Workload`), [`workload_config.py`](../../models/tt_transformers/tt/auto_shard/cost_model/workload_config.py), and [`mesh_selection.py`](../../models/tt_transformers/tt/auto_shard/cost_model/mesh_selection.py) (`ModelShapes`, `MeshPlan`, `model_shapes()`).
- **Mesh & TP/DP Enumeration:** `mesh_splits()`, `apply_max_splits()`, `dp_plan()`, `global_batch_candidates()`, and `rank_global_batch()` enumerate feasible mesh shapes (`1x1`, `1x2`, `1x4`, `2x2`), DP splits, and TP groups subject to head/hidden divisibility and device DRAM capacity (`default_memory_params()`).
- **Attention & MLP Weight Sharding:** [`sharding.py`](../../models/tt_transformers/tt/auto_shard/cost_model/sharding.py) enumerates `(intermediate_axis, model_axis)` weight-sharding pairs for Attention and MLP (e.g., `[1, None]` intermediate-axis TP vs. `[None, 1]` model-axis TP vs. `2x2` 2D axes `[0, 1]`, `[1, 0]`, etc.).
- **Collective Communication (CCL):** [`ccl_auto_shard.py`](../../models/tt_transformers/tt/auto_shard/ccl_auto_shard.py) automatically inserts `AllReduce`, `AllGather`, or `ReduceScatter` based on producer/consumer sharding axes, while `_beta()` and `mesh_cost()` in `mesh_selection.py` model Ethernet link bandwidth and `fixed_decode_cost()` accounts for host/device sampling.
- **Cost Models:** [`cost_models.py`](../../models/tt_transformers/tt/auto_shard/cost_model/cost_models.py) and `mesh_cost()` combine per-chip weight/KV DRAM streaming, compute, and CCL latency under an all-DRAM (`DDD`) activation baseline.

---

## 2. Intra-Chip Optimization (D / I / S Placement)

### 2.1 Placement Space
Each decoder layer independently assigns activation residency across three roles (`27 = 3^3` combinations):
- **Residual (`r`):** Residual stream and RMSNorm inputs/additions (`D`, `I`, `S`).
- **Attention (`a`):** QKV/output projections and attention intermediates (`D`, `I`, `S`).
- **MLP (`m`):** Gate/up/down projections and SwiGLU intermediates (`D`, `I`, `S`).

Policy encoding is defined in [`act_layout.py`](../../models/tt_transformers/tt/auto_shard/act_layout.py) (`ActivationResidency`, `resolve_activation_residency()`, `ensure_activation_residency()`), where `D = dram` (interleaved DRAM), `I = l1` (interleaved L1), and `S = auto` (width-sharded L1).

### 2.2 First-Principles Unfitted Analytical Model (`local_analytical.py`)
Unlike earlier measurement-fitted regression models (`v1`/`v2`/`v3` in `cost_model/calibration/`), the final selector in [`local_analytical.py`](../../models/tt_transformers/tt/auto_shard/cost_model/local_analytical.py) uses **zero fitted decoder-latency parameters**. Every hardware constant comes from Tenstorrent architectural specifications (`HardwareResources`):
- **Architectural constants:** `BW_DRAM_act = 190.0 GB/s`, `BW_L1_NOC = 512.0 GB/s`, `tau_disp = 3.00 µs`.
- **Operation shapes & core grids:** `local_operation_shapes()` (`LocalOperationShapes`) computes exact per-chip padded tile dimensions from `(mesh_shape, attention_axes, mlp_axes)`. `resolved_execution_mapping_for()` (`ResolvedExecutionMapping`) enumerates feasible compute/storage core grids (e.g., `[4, 4]`, `[4, 8]`, `[6, 8]`), matmul program configs (`_matmul_op_from_cfg()`, `in0_block_w`, `per_core_N`, `out_subblock_w`), and L1 capacity/workspace constraints (`rejection()`).
- **Cost breakdown (`estimate_cost_terms()`, `LocalCostBreakdown`):** Relative to the all-DRAM (`DDD`) baseline, the model sums:
  $$\Delta T_{\text{local}} = \frac{\Delta B_{\text{DRAM}}}{190\,\text{GB/s}} + \frac{\Delta B_{\text{L1/NoC}}}{512\,\text{GB/s}} + \Delta T_{\text{layout\_conv}} + \Delta T_{S\text{-compute}} + \Delta T_{S\text{-NoC}} + (\Delta N_{\text{disp}} \cdot 3.00\,\mu\text{s})$$
  where width-sharded `S` kernels ([`width_shard_cost.py`](../../models/tt_transformers/tt/auto_shard/width_shard_cost.py)) explicitly charge per-matmul `row_all_reduce` / `column_all_reduce` NoC traffic and extra shard/reshard dispatch ops (`dispatch_ops_delta`).

### 2.3 Runtime Integration
- Decoder wiring: [`model_auto_shard.py`](../../models/tt_transformers/tt/auto_shard/model_auto_shard.py), [`decoder_auto_shard.py`](../../models/tt_transformers/tt/auto_shard/decoder_auto_shard.py), [`attention_auto_shard.py`](../../models/tt_transformers/tt/auto_shard/attention_auto_shard.py), [`mlp_auto_shard.py`](../../models/tt_transformers/tt/auto_shard/mlp_auto_shard.py).
- Local layout & width-sharded kernels: [`local_layout.py`](../../models/tt_transformers/tt/auto_shard/local_layout.py), [`attention_local_layout.py`](../../models/tt_transformers/tt/auto_shard/attention_local_layout.py), [`mlp_local_layout.py`](../../models/tt_transformers/tt/auto_shard/mlp_local_layout.py), [`rmsnorm_auto_shard.py`](../../models/tt_transformers/tt/auto_shard/rmsnorm_auto_shard.py).
- Entry demo: [`models/tt_transformers/demo/simple_text_demo_auto_shard.py`](../../models/tt_transformers/demo/simple_text_demo_auto_shard.py).

---

## 3. Joint Optimization

Implemented in [`joint_selection.py`](../../models/tt_transformers/tt/auto_shard/cost_model/joint_selection.py) (`CompleteExecutionPlan`, `rank_complete_plans()`):
1. `mesh_selection.py` enumerates all feasible inter-chip `(mesh, TP/DP, attention_axes, mlp_axes)` plans and evaluates their all-DRAM baseline cost $T_{\text{inter}}(\text{DDD})$.
2. For each feasible inter-chip plan within local scope (`batch=1, DP=1` in production; `batch>1, DP=1` exploratory support in commit `f67f646ad5`), `local_analytical.py` evaluates all 27 `D/I/S` local policies using that plan's **actual per-chip tensor dimensions** (e.g., `1x4` `[1,null]` vs `[null,1]` changes MLP hidden width from `3584` to `14336`, shifting the `IDI` vs `IDS` winner).
3. Each complete plan is scored as $T_{\text{joint}} = T_{\text{inter}}(\text{DDD}) + \Delta T_{\text{local}}$ (all-DRAM is used as the reference so $\Delta T_{\text{local}}(\text{DDD}) = 0$ and cross-chip weight/KV/CCL costs are never double-counted).
4. `rank_complete_plans()` sorts all feasible `(inter-chip, intra-chip)` plans globally and pins the winning `CompleteExecutionPlan` before opening TTNN devices.

### Current Limitations
- Production joint local placement is gated to `batch=1, DP=1`, traced decode (`enable_program_trace=True`); `batch>1, DP=1` was validated only as an exploratory prototype (`Llama-3.2-1B` `B=64` on `N150`).
- Some `S` (width-sharded) attention/MLP policies fail strict numerical validation (`PCC >= 0.999`, `NRMSE <= 0.05`) on specific `1x1` models (recorded explicitly in evaluation JSONs/CSVs rather than silently excluded).
