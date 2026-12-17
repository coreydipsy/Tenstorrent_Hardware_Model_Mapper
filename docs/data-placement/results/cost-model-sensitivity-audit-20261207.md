# Local analytical cost-model sensitivity audit (2026-12-07)

This is an audit of the unchanged profile-free estimator; no coefficients or
selection behavior were modified.

## Findings

1. `estimate_cost_terms()` models every activation transfer as
   `32 * dim * bytes`, regardless of mesh shape, model-axis sharding, local
   hidden width, or the selected core grid. The only candidate-dependent
   differences are the number of residency crossings and a fixed QKV staging
   term.
2. `local_bytes_per_second` is initialized to the DRAM interleaved bandwidth
   proxy. There is no measured local-NoC/L1 bandwidth term in the default
   profile.
3. Attention/MLP kernel, launch/synchronization, active-core, and program
   geometry coefficients are all zero by default. Width-sharded MLP therefore
   has no analytical penalty for extra conversions, contraction programs, or
   reduced utilization.
4. Before device construction, an `auto` grid contributes one active core in
   the estimator. This is deliberately conservative for feasibility, but it
   is not a performance model of the shape-driven grid selected at runtime.

These are sufficient to explain the observed near-identical winners across
the five completed single-chip 27-way cells. The model currently predicts a
residency traffic ordering, not a local execution ordering. The measured
27-way results must therefore remain the baseline comparison; no fitted
profile is being promoted from this audit.

## Required next measurements

Before changing the default estimator, collect matched held-out measurements
that isolate one factor at a time:

* same model/mesh/weights with DRAM, L1-interleaved, and width-sharded L1 for
  each role independently;
* the actual padded local tensor dimensions and selected grid for every run;
* layout-conversion and NoC traffic timing boundaries separately from decoder
  TPOT;
* at least two model dimensions and both 1x4 and 2x2 topologies, once the
  fabric is stable;
* repeated timings for width-sharded MLP programs to estimate active-core and
  program-geometry terms.

The current estimator and predictions remain frozen as the comparison
baseline. A future shape-aware estimator may use local dimensions and actual
grid/program metadata, but must be source-frozen and evaluated on held-out
models/meshes before becoming the default joint ranker.
