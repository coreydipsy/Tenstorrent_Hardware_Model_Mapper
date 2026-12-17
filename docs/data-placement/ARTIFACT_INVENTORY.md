# Artifact Inventory

Large binary tensor dumps (`*.pt`), raw per-run hardware logs, and HuggingFace model checkpoints are excluded from the public repository. All quantitative metrics, frozen analytical predictions, CSV/JSON summaries, numerical validation records, and vector PDF/PNG figures are included directly in the repository.

## 1. Datasets & Summaries Included in This Repository

- `docs/data-placement/results/unified-27way-single-chip-evaluation-20261208.{json,csv,md}` & `unified-27way-single-chip-summary-20261208.{csv,md}` — Consolidated 5-model × `{128, 2048}` × 27-policy (`270`-row) single-chip evaluation.
- `docs/data-placement/results/unified-dis-evaluation-s1x1-augmented-20261208.{json,md}` — Multi-study replay across 15 D/I studies and 6-model multi-mesh joint summary.
- `docs/data-placement/results/llama31-joint-search-presentation-20261208.md` & `experiments/placement_throughput/results/llama31-joint-search-20261208/results.csv` — Complete 27/27 `Llama-3.1-8B` inter-chip + intra-chip joint search.
- `experiments/placement_throughput/results/llama31-joint-search-20261208/numerical-validation/summary.json` — `PCC`, `NRMSE`, and `trace`-exactness validation for key `1x4` and `1x2` joint plans.
- `experiments/placement_throughput/results/llama31-1x4-weight-placement-interaction-20261208/combined-summary.{json,md}` — Paired `1x4` `IDI` vs. `IDS` crossover study.
- `docs/cs252a-final-report/` — Vector PDF/PNG figures, LaTeX tables, source CSVs, and `scripts/generate_all.py`.

## 2. Excluded Artifacts

- **Tensor snapshots (`*.pt`) and raw per-run hardware logs (~75 GB):** Too large for Git; quantitative metrics and validation outputs are preserved in the JSON/CSV summaries above.
- **Model checkpoints:** Download directly from HuggingFace (see [`docs/autoshard/SETUP.md`](../autoshard/SETUP.md)).
- **Internal development logs and branch archives:** Retained in the private research archive.
