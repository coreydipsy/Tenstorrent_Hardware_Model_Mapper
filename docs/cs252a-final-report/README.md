# CS 252A Final Report — Intra-Chip & Joint Placement Artifacts

This directory contains publication-ready IEEE double-column vector PDFs, LaTeX tables, source CSV files, suggested captions, and the reproducible plotting script for the intra-chip and joint placement evaluation section.

All results are derived from existing frozen predictions and hardware measurements on the `data-placement` branch (no additional hardware experiments or cost-model fitting were performed).

## Directory Structure

- `figures/` — Vector PDF figures formatted for IEEE 10-pt double-column (`3.50 in` single-column, `7.16 in` double-column, `Liberation Sans` / Arial-metric font, red/black/slate/hatched-gray palette):
  - `fig1_local_placement_selection.pdf` (double-column)
  - `fig2_performance_improvement.pdf` (single-column)
  - `fig3_joint_optimization.pdf` (double-column)
  - `fig4_width_sharding_impact.pdf` (double-column)
- `tables/` — `booktabs` LaTeX tables:
  - `table1_single_chip_summary.tex`
  - `table2_joint_strategies.tex`
- `data/` — Exact CSV data tables backing each figure and LaTeX table.
- `captions.tex` — Suggested LaTeX `\caption` and `\label` blocks for Figures 1–4.
- `scripts/generate_all.py` — Self-contained script regenerating all CSVs, `.tex` tables, and `.pdf` figures.

## Provenance & Verification

1. **Figure 1 & Table 1 (`fig1_local_placement_selection.pdf`, `table1_single_chip_summary.tex`):**
   - **Sources:** `docs/data-placement/results/unified-27way-single-chip-evaluation-20261208.json` and `unified-27way-single-chip-summary-20261208.csv`, evaluated against frozen predictions `unified-27way-single-chip-predictions-20261208.json`.
   - **Coverage:** All 5 models (`Llama-3.1-8B`, `Llama-3.2-1B`, `Phi-3.5-mini-instruct`, `Qwen2.5-1.5B`, `Qwen2.5-7B`) × 2 prompt lengths (`128`, `2048`), `27/27` policies per cell (`270` total), `gen=128`, `B=1`, `DP=1`.
   - **Numerical status:** Strict admission (`PCC >= 0.999`, `NRMSE <= 0.05`, eager-vs-trace) is tracked per policy; failing policies are shown hatched in Figure 1 and separated from `Regret_valid` in Table 1.

2. **Figure 2 (`fig2_performance_improvement.pdf`):**
   - **Sources:** `docs/data-placement/results/unified-27way-single-chip-evaluation-20261208.json` (`1x1`, `P=128` for `Llama-3.2-1B` `-4.38%` and `Qwen2.5-1.5B` `-3.14%`), `docs/data-placement/results/unified-dis-evaluation-s1x1-augmented-20261208.json` (`1x4` for `Phi-3.5-mini-instruct` `-3.12%`, `Qwen2.5-7B` `-2.91%`, `Gemma-3-27B` `-2.14%`), and `experiments/placement_throughput/results/llama31-joint-search-20261208/` (`Llama-3.1-8B` `1x4 [1,null]/[1,null]`, `-3.30%`, 3 reps). Six-model mean reduction: **3.17% (3.2%)**.
   - **Numerical status:** `Llama-3.2-1B (1x1)`, `Qwen2.5-1.5B (1x1)`, `Qwen2.5-7B (1x4)`, and `Llama-3.1-8B (1x4)` are numerically validated (`PCC >= 0.999`, `NRMSE <= 0.05`, trace-exact). `Phi-3.5-mini-instruct (1x4)` and `Gemma-3-27B (1x4)` are explicitly marked **timing-only** (`*`, hatched).

3. **Figure 3 & Table 2 (`fig3_joint_optimization.pdf`, `table2_joint_strategies.tex`):**
   - **Sources:** `experiments/placement_throughput/results/llama31-joint-search-20261208/results.csv`, `docs/data-placement/results/llama31-joint-search-presentation-20261208.md`, and `experiments/placement_throughput/results/llama31-joint-search-20261208/numerical-validation/summary.json`.
   - **Coverage:** All 27 feasible `(mesh, attn_axes, mlp_axes)` plans for `Llama-3.1-8B` (`B=1`, `DP=1`, `P=128`, `G=128`). Sequential and Joint AutoShard select the exact same plan (`1x4 [1,null]/[1,null] IDI`, `28.090 ms/token`, `-3.30%` vs. `DDD`, `PCC=1.0`, `NRMSE=0.0`, trace exact).

4. **Figure 4 (`fig4_width_sharding_impact.pdf`):**
   - **Sources:** `experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/combined-summary.json` (hardware repetitions) and `docs/data-placement/results/llama31-1x4-weight-placement-interaction-predictions-20261208.json` (frozen analytical terms).
   - **Numerical status:** `1x4 [1,null]/[1,null]` (`DDD`, `IDI`) and `1x4 [1,null]/[null,1]` (`DDD`, `IDS`) passed eager+trace validation (`PCC=1.0`, `NRMSE=0.0`) in `numerical-validation/summary.json`.

## Reproducing

```bash
python docs/cs252a-final-report/scripts/generate_all.py
```
