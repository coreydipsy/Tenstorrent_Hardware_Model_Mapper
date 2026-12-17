# Presentation figures and data for Overleaf

Snapshot: tt_mapper_workshop.pptx, 46 slides, exported 2026-11-04.
Drive source: https://docs.google.com/presentation/d/1N_FEPkIa-1KL41UT7GrZeWHj2f6sSQZV/edit

## Quick start

Upload `overleaf_project.zip` using Overleaf → New Project → Upload Project.
Select `main.tex` and pdfLaTeX. It is a working atlas of all 46 slides, including
slides hidden in the original presentation. The original PowerPoint is preserved.
For your paper, use the standalone PDFs in `figures/` with `\includegraphics`.
See `example_figure.tex` for a copyable snippet and `slide_index.csv` for the
slide title, plot PDF, PNG/SVG alternatives, and corresponding data files.

## Contents

- `figures/`: original vector plot PDFs with whitespace cropped; native diagrams,
  tables, and text compositions are provided as faithful slide PDFs.
- `figures_png/`: original-resolution plot PNGs or slide previews.
- `figures_svg/`: original SVGs where the source authoring pipeline produced them.
- `slides_pdf/`, `slides_png/`: every slide, including hidden appendix material.
- `embedded_images/`: exact original embedded bitmap bytes from the PowerPoint.
- `data/`: per-run CSVs, plotted values, numerical JSON, validation summaries,
  and CSV exports of native PowerPoint tables.
- `notes/`: full slide text, original speaker notes, and native shape/table data.
- `presentation/`: the verified PPTX and a full PDF with all 46 slides visible.

The separate `sources_and_provenance.zip` includes the original authoring scripts,
input snapshots, manifests, source hashes, measurement journals, method reports,
and cited data-placement source files pinned to a Git commit. Existing authoring
scripts may reference the original repository/worktrees and are retained as
provenance; they are not claimed to run standalone. No scripts are needed for
LaTeX inclusion. `SHA256SUMS.txt` verifies the files in each ZIP.

## Interpreting the data

Keep forced-host and default sampling separate. Historical AUTO baselines may be
reused and temporally separated. Latest per-ID canonical CSVs are authoritative;
append-only journals can contain prior failed attempts. Do not concatenate data
snapshots as independent observations. Timed-phase proxy = batch * TTFT +
(decode_steps - 1) * decode_ms; compilation and the first decode step are excluded.
Three successful repetitions underlie each complete configuration. Whiskers are
observed min/max, not confidence intervals. KV-size plots are analytical estimates,
not hardware memory measurements. Speaker notes preserve limitations and versions.

New max-TP results are slides 20, 21, 24, and 26. All 105 fresh runs selected 1x4
and passed; earlier max-TP selected 2x2. Qwen default sampling behaves differently
from forced-host sampling. Data-placement results are separate single-chip studies.
Its original per-run JSON and reports were retrieved from the branch cited by the
deck, pinned to the commit recorded in `external_source_provenance.json`.

The ZIPs contain numerical observations and provenance, not model weights, tensor
caches, or full hardware log trees. Original raw-log paths and hashes remain in
the measurement records where available. Use the CSV/JSON for analysis and plotting.

## Regenerate the new max-TP plot independently

Install `scripts/requirements.txt` and run `python scripts/replot_max_tp.py`.
This standalone script uses only the packaged CSV/JSON and writes PDF/PNG/SVG
and a ratio CSV under `regenerated/`. It was executed successfully during export.
The original presentation styling remains available in `figures/`.
