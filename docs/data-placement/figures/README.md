# Data-placement figures

These figures use the completed Qwen2.5-1.5B, four-chip 1×4 hardware study.
They show the measured end-to-end TPOT for every admitted local-placement
candidate, the fitted latency predictions, and the regret of the automatically
selected candidate against the measured winner.

- `local-placement-candidate-tpot`: candidate search space and automatic choice.
- `local-placement-predicted-vs-measured`: calibration quality across contexts.
- `local-placement-selection-regret`: selection quality; the dashed line is the 3% acceptance budget.

The `R`, `A`, and `M` labels denote residual, attention, and MLP activation
policies. `dram`, `l1`, and `l1w2` denote residency/layout families recorded in
the study registry.
