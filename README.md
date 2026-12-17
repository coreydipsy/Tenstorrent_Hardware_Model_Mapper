# AutoShard: Automatic Tensor Sharding and Hardware-Aware Placement for LLMs on Many-Core AI Accelerators

**AutoShard** is a research prototype built on Tenstorrent TT-Metal / TT-NN (`tt_transformers`) that jointly optimizes **inter-chip** tensor/data parallelism (`1x1`, `1x2`, `1x4`, `2x2` Wormhole meshes) and **intra-chip** activation memory placement (**D**RAM-interleaved, L1-**I**nterleaved, and L1 width-**S**harded) for LLM decode inference.

> **Research Prototype Notice:** AutoShard is an academic research prototype developed for hardware-aware mapping studies on Tenstorrent Wormhole systems rather than a production-ready inference framework. Production local placement execution is currently gated to `batch=1`, `DP=1`, and traced decode.

---

## Motivation & Main Contributions

Manual tensor-parallel and memory-placement tuning on many-core AI accelerators requires balancing off-chip DRAM bandwidth, on-chip SRAM (L1) capacity, Network-on-Chip (NoC) collective traffic, and kernel dispatch overhead. AutoShard automates this mapping in three stages:

1. **Inter-Chip Tensor & Data Parallel Mapping:** Enumerates feasible mesh shapes, TP/DP splits, and per-module `(intermediate_axis, model_axis)` weight-sharding configurations, automatically inserting `AllReduce`, `AllGather`, or `ReduceScatter` collectives.
2. **First-Principles Intra-Chip D/I/S Analytical Cost Model:** Models residual, attention, and MLP activation placement across all 27 (`3³`) `D/I/S` combinations using architectural hardware constants (`190 GB/s` DRAM, `512 GB/s` L1/NoC, `3.0 µs` traced dispatch) with zero fitted decoder-latency parameters.
3. **Joint Inter-Chip + Intra-Chip Selection:** Evaluates intra-chip placement costs under each inter-chip plan's actual per-chip tensor dimensions (`rank_complete_plans`) before opening devices.

---

## System Architecture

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

- **Inter-Chip Optimization:** [`models/tt_transformers/tt/auto_shard/cost_model/mesh_selection.py`](models/tt_transformers/tt/auto_shard/cost_model/mesh_selection.py), [`sharding.py`](models/tt_transformers/tt/auto_shard/cost_model/sharding.py), [`ccl_auto_shard.py`](models/tt_transformers/tt/auto_shard/ccl_auto_shard.py).
- **Intra-Chip D/I/S Model & Runtime:** [`local_analytical.py`](models/tt_transformers/tt/auto_shard/cost_model/local_analytical.py), [`act_layout.py`](models/tt_transformers/tt/auto_shard/act_layout.py), [`local_layout.py`](models/tt_transformers/tt/auto_shard/local_layout.py), [`width_shard_cost.py`](models/tt_transformers/tt/auto_shard/width_shard_cost.py).
- **Joint Optimizer:** [`joint_selection.py`](models/tt_transformers/tt/auto_shard/cost_model/joint_selection.py).

---

## Key Experimental Results (Tenstorrent Wormhole N300x1x4)

- **Single-Chip 27-Way Selection (`5` models × `P ∈ {128, 2048}`, `270` configs):** **`0.58%`** mean selection regret vs. fastest numerically valid policy (`0.61%` raw; max `2.66%`), **`0.617`** mean Spearman rank correlation.
- **Performance Improvement vs. All-DRAM (`DDD`) (`6` models, `B=1`):** **`3.2%`** (`3.17%`) mean decode latency reduction across `Llama-3.2-1B`, `Qwen2.5-1.5B`, `Phi-3.5-mini`, `Qwen2.5-7B`, `Llama-3.1-8B`, and `Gemma-3-27B`.
- **Joint Evaluation (`Llama-3.1-8B`, all `27` feasible inter-chip plans):** Local placement improves `24/27` plans over `DDD` (up to **`-8.24%`** on `1x2 IDI`). Both sequential and joint AutoShard select `1x4 [1,null]/[1,null] IDI` (`28.09 ms/token`, **`-3.30%`** vs. `DDD`, `PCC=1.0`, `NRMSE=0.0`).
- **Weight-Sharding × Local-Placement Crossover (`1x4`):** Intermediate-axis MLP sharding favors `IDI` (`28.09` vs. `29.78 ms/token`), while model-axis MLP sharding reverses the winner to width-sharded `IDS` (`34.63` vs. `35.26 ms/token`) due to `-1.28 ms/token` modeled `S`-NoC collective savings.

<p align="center">
  <img src="docs/cs252a-final-report/figures/fig1_local_placement_selection-1.png" width="49%" alt="Local Placement Selection" />
  <img src="docs/cs252a-final-report/figures/fig2_performance_improvement-1.png" width="44%" alt="Performance Improvement vs DDD" />
</p>
<p align="center">
  <img src="docs/cs252a-final-report/figures/fig3_joint_optimization-1.png" width="49%" alt="Llama-3.1-8B Joint Optimization" />
  <img src="docs/cs252a-final-report/figures/fig4_width_sharding_impact-1.png" width="49%" alt="Width Sharding Crossover" />
</p>

---

## Hardware & Software Requirements

- **Hardware:** Tenstorrent Wormhole (`n150` or 2-card `n300` 4-chip cluster supporting `1x1`, `1x2`, `1x4`, `2x2` meshes).
- **System Software:** Ubuntu `22.04.5 LTS`, `TT-KMD 2.4.1`, `tt-smi >= 4.0.0`, Wormhole firmware bundle `19.5.0`.
- **Runtime:** [Tenstorrent TT-Metal](https://github.com/tenstorrent/tt-metal) (`v0.65` era; see Reproducibility Limitations below regarding the private collaborator `dp` runtime branch), Python `3.11.15`, `torch 2.11.0+cpu`, `transformers 4.53.0`, `numpy 1.26.4`, `scipy 1.17.1`, `matplotlib 3.11.0`, `pytest 9.0.3`.

---

## Quick Start

### 1. Host-Only Regeneration (No Hardware Required)
Regenerate all final-report PDFs, LaTeX tables, and CSV summaries from archived results:
```bash
python3 docs/cs252a-final-report/scripts/generate_all.py
python3 experiments/placement_throughput/export_unified_27way_tables.py
```

### 2. Host-Side Unit Tests
```bash
pytest experiments/placement_throughput/test_block_placement.py \
       experiments/placement_throughput/test_joint_plan_benchmark.py \
       experiments/placement_throughput/test_residency_repetitions.py \
       experiments/placement_throughput/test_summarize_residency_repetitions.py -q
```

### 3. Hardware Execution (Wormhole Host)
```bash
cp docs/autoshard/env.template.sh env.local.sh
# Edit TT_METAL_RUNTIME_ROOT and HF_MODEL in env.local.sh
source env.local.sh

MESH_DEVICE=AUTO AUTO_SHARD_JOINT_SELECTION=1 \
  python3 -m pytest models/tt_transformers/demo/simple_text_demo_auto_shard.py \
  -k 'performance and batch-1 and not ci' \
  --data_parallel 1 --max_generated_tokens 128 --repeat_batches 1 --stop_at_eos 0
```

---

## Documentation Index

- [`docs/autoshard/SETUP.md`](docs/autoshard/SETUP.md) — Environment, Wormhole topology, firmware/KMD, and checkpoint setup.
- [`docs/autoshard/ARCHITECTURE.md`](docs/autoshard/ARCHITECTURE.md) — Detailed inter-chip, intra-chip (`D/I/S`), and joint optimization architecture.
- [`docs/autoshard/REPRODUCIBILITY.md`](docs/autoshard/REPRODUCIBILITY.md) — Exact experiment commands, numerical thresholds (`PCC >= 0.999`, `NRMSE <= 0.05`), and host-only scripts.
- [`docs/autoshard/FINDINGS.md`](docs/autoshard/FINDINGS.md) — Consolidated empirical findings, negative results, and model weaknesses.
- [`docs/data-placement/ARTIFACT_INVENTORY.md`](docs/data-placement/ARTIFACT_INVENTORY.md) — Preserved datasets vs. excluded large binary/checkpoint artifacts.
- [`docs/cs252a-final-report/`](docs/cs252a-final-report/README.md) — Publication-ready IEEE figures, LaTeX tables, captions, and CSVs.

---

## Repository Structure

```
Tenstorrent_Hardware_Model_Mapper/
├── models/tt_transformers/
│   ├── demo/simple_text_demo_auto_shard.py      # AutoShard demo & benchmark entrypoint
│   └── tt/auto_shard/
│       ├── act_layout.py, local_layout.py       # D/I/S residency & layout conversions
│       ├── attention_auto_shard*.py, mlp_*.py   # Inter-chip & local-layout module wrappers
│       ├── width_shard_cost.py                  # Width-sharded (S) NoC & dispatch accounting
│       └── cost_model/
│           ├── mesh_selection.py, sharding.py   # Inter-chip mesh, TP/DP & weight-axis search
│           ├── local_analytical.py              # Unfitted first-principles D/I/S cost model
│           └── joint_selection.py               # Joint CompleteExecutionPlan ranker
├── experiments/placement_throughput/            # Experiment scripts, results CSV/JSON, & unit tests
├── docs/
│   ├── autoshard/                               # Setup, architecture, reproducibility, & findings
│   ├── cs252a-final-report/                     # IEEE PDF/PNG figures, LaTeX tables, & CSVs
│   └── data-placement/                          # Design docs & consolidated experimental summaries
└── INSTALLING.md, tech_reports/, LICENSE        # Upstream TT-Metal docs & Apache-2.0 license
```

---

## Known Limitations

1. **Runtime Scope:** Production local placement execution is gated to `batch=1`, `DP=1`, and traced decode (`batch>1` was explored only on a `Llama-3.2-1B` `B=64` prototype).
2. **Companion Runtime Availability:** Hardware runs used a collaborator `tt-metal` `dp` branch (`38cbce4d3b`) that is not currently mirrored publicly; external hardware reproduction requires building a compatible upstream `tenstorrent/tt-metal` release.
3. **Partial Multi-Mesh Numerical Validation:** On the `Llama-3.1-8B` 27-config joint matrix, 4 key configurations (`1x1 III`, `1x2 IDI`, `1x4 IDI`, `1x4 IDS`) passed strict `PCC >= 0.999 / NRMSE <= 0.05 / trace-exact` validation; the remaining 23 pairs are timing-only.
4. **Analytical Model Offset:** Under `1x4` model-axis sharding, `local_analytical.py` captures the relative `IDS < IDI < DDD` ordering but underpredicts absolute latency by `6–7 ms/token`.

---

## Authors, Attribution, License & Citation

Developed by Corey (`coreydipsy`) and Abhinav (`abhip02`) as part of the CS 252A research project, building upon [Tenstorrent TT-Metal](https://github.com/tenstorrent/tt-metal). Licensed under the Apache License 2.0 ([`LICENSE`](LICENSE)).

```bibtex
@misc{autoshard2026,
  title  = {AutoShard: Automatic Tensor Sharding and Hardware-Aware Placement for LLMs on Many-Core AI Accelerators},
  author = {coreydipsy and abhip02},
  year   = {2026},
  url    = {https://github.com/coreydipsy/Tenstorrent_Hardware_Model_Mapper}
}
```
