# AutoShard Reproducibility Guide

All tables, figures, and quantitative summaries in the paper and CS 252A final report can be **regenerated on any host machine without Tenstorrent hardware** from the archived JSON/CSV artifacts committed to Git.

---

## 1. Host-Only Regeneration (No Hardware Required)

### 1.1 CS 252A Final-Report Figures, LaTeX Tables, and CSVs
```bash
python docs/cs252a-final-report/scripts/generate_all.py
```
Outputs to `docs/cs252a-final-report/{figures,tables,data}/`.

### 1.2 Experiment 1: Five-Model Single-Chip 27-Way Evaluation
```bash
python experiments/placement_throughput/evaluate_unified_27way.py --evaluate --allow-source-drift
python experiments/placement_throughput/export_unified_27way_tables.py
```
Reads frozen predictions (`docs/data-placement/results/unified-27way-single-chip-predictions-20261208.json`) and archived hardware summaries, regenerating:
- `docs/data-placement/results/unified-27way-single-chip-evaluation-20261208.{json,csv,md}`
- `docs/data-placement/results/unified-27way-single-chip-summary-20261208.{csv,md}`

### 1.3 Experiment 2: Llama-3.1-8B 27-Config Joint Search
```bash
python experiments/placement_throughput/render_llama31_joint_search.py
python experiments/placement_throughput/plot_llama31_joint_search.py
```
Regenerates `docs/data-placement/results/llama31-joint-search-presentation-20261208.md` and `docs/data-placement/figures/llama31-joint-search-20261208.{pdf,png}` from `experiments/placement_throughput/results/llama31-joint-search-20261208/results.csv`.

### 1.4 Host-Side Unit Tests
```bash
pytest experiments/placement_throughput/test_block_placement.py \
       experiments/placement_throughput/test_joint_plan_benchmark.py -q
```
*(34/34 tests pass on host; `test_unified_dis_replay.py` compares `local_analytical.py` SHA-256 against an earlier pre-`batch>1` manifest, while `evaluate_unified_27way.py --freeze` confirms 0 numerical diffs at `B=1`.)*

---

## 2. Hardware Experiment Commands (Wormhole Machine)

Prerequisites: `source env.local.sh` (see `docs/autoshard/SETUP.md`) and verify hardware health (`python experiments/placement_throughput/fabric_health.py`).

### 2.1 Single-Chip 27-Way D/I/S Evaluation (`1x1`, `B=1`, `P ∈ {128, 2048}`, `G=128`)
```bash
python experiments/placement_throughput/run_unified_27way_missing.py \
  --allow-source-drift \
  --models Llama-3.1-8B Llama-3.2-1B Phi-3.5-mini-instruct Qwen2.5-1.5B Qwen2.5-7B
```
- **Outputs:** Per-model study directories under `experiments/placement_throughput/block_hardware_results/<model>-1x1-27way-current-s-20261208/` and finalized via `finalize_unified_27way_queue.py`.

### 2.2 Llama-3.1-8B Joint Inter-Chip + Intra-Chip Matrix (`27` feasible plans, `P=128`, `G=128`)
```bash
python experiments/placement_throughput/run_llama31_joint_matrix.py
```
- **Outputs:** `experiments/placement_throughput/results/llama31-joint-search-20261208/results.csv` and per-plan logs under `runs/`.

### 2.3 Numerical Correctness Validation (`eager` vs. `DDD`, `trace` vs. `eager`)
Thresholds enforced in `experiments/placement_throughput/block_placement_python.py`:
- **Eager vs. DRAM (`DDD`) baseline:** `PCC >= 0.999` and `NRMSE <= 0.05` across output logits, hidden states, and per-device KV-cache shards.
- **Trace vs. Eager:** Exact tensor equality (`exact_mismatch_count == 0`).

To run joint-plan numerical validation on key `1x4` and `1x2` configurations:
```bash
python experiments/placement_throughput/run_llama31_joint_correctness.py
```
- **Output:** `experiments/placement_throughput/results/llama31-joint-search-20261208/numerical-validation/summary.json`.

### 2.4 `1x4` Weight-Sharding × Local-Placement Crossover (`IDI` vs. `IDS`)
```bash
python experiments/placement_throughput/freeze_weight_shard_interaction.py
# Paired hardware queue:
python experiments/placement_throughput/run_residency_repetitions.py \
  --manifest experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/queue-manifest.json
```

### 2.5 Inter-Chip-Only, Varying-Context, TP/DP & Heuristic Sweeps
Inter-chip sweeps (mesh selection, context length, TP/DP, heuristics) are invoked via `models/tt_transformers/demo/simple_text_demo_auto_shard.py` with `MESH_DEVICE=AUTO`, `AUTO_SHARD_JOINT_SELECTION=0` (or `1`), and `FORCE_MESH` / `AUTO_DP` flags; see [`docs/data-placement/README.md`](../data-placement/README.md) and [`experiments/placement_throughput/`](../../experiments/placement_throughput/).

---

## 3. Measurement Provenance & Validation Classification

| Study / Dataset | Coverage | Timing Reps | Numerical Validation Status |
|---|---|---:|---|
| 5-Model `1x1` 27-way (`P=128, 2048`) | `10/10` workloads × `27/27` policies (`270` rows) | 3 per policy | Strict `PCC/NRMSE/trace` evaluated on every row; failures explicitly preserved |
| `Llama-3.1-8B` Joint Matrix (`1x1, 1x2, 1x4, 2x2`) | `27/27` feasible inter-chip pairs (`DDD` + selected) | 1–3 (`1x4` winners: 3–5) | `1x4 [1,null]/[1,null]` (`DDD, IDI`), `1x4 [1,null]/[null,1]` (`DDD, IDS`), `1x2 [1,null]/[1,null]` (`DDD, IDI`), and `1x1` (`DDD, III`) **numerically validated** (`PCC=1.0, NRMSE=0.0`); remaining 23 pairs are **timing-only** |
| `1x4` Crossover (`Llama-3.1-8B` `IDI` vs `IDS`) | `2` weight splits × `{DDD, IDI, IDS}` | 3–5 paired | `DDD`, `IDI` (intermediate-axis) and `DDD`, `IDS` (model-axis) **numerically validated** (`PCC=1.0, NRMSE=0.0`) |
| 6-Model Presentation Comparison | `Llama-3.2-1B`, `Qwen2.5-1.5B` (`1x1`); `Phi-3.5-mini`, `Qwen2.5-7B`, `Llama-3.1-8B`, `Gemma-3-27B` (`1x4`) | 3+ | `Llama-3.2-1B`, `Qwen2.5-1.5B`, `Qwen2.5-7B`, `Llama-3.1-8B` **numerically validated**; `Phi-3.5-mini (1x4)` and `Gemma-3-27B (1x4)` **timing-only** |
| Exploratory `B>1` (`Llama-3.2-1B` `B=64` on `N150`) | Single exploratory prototype | — | Prototype commit `f67f646ad5`; not generalized to all models |
