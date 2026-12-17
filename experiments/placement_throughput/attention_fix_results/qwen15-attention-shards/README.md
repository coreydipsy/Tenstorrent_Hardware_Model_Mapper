# Qwen2.5-1.5B attention core-sharding admission

Real Wormhole device 0, reference backend, batch 1, 28 layers, 128 decode iterations, trace enabled, and the frozen DRAM token trajectory. Numerical gates remained PCC >= 0.999 and NRMSE <= 0.05.

Three variants were evaluated on 2, 4, and 8 cores:

1. BF8 QKV and output projections width-sharded: all grids executed but were rejected at `cache/128/5/v` (PCC 0.99844164, NRMSE 0.05580513).
2. BF16 QKV with both projections width-sharded: all grids were rejected at `hidden/128/0` (PCC 0.95704287, NRMSE 0.29153283).
3. Baseline DRAM QKV with only the output projection width-sharded: all grids executed but accumulated to the same layer-5 value-cache rejection as variant 1.

The DRAM baseline passed eager, exact trace replay, three timing repetitions, and smoke in every completed study. The shard candidates are executable, but none is numerically admitted, so they must remain unavailable to automatic selection. The core-count-independent failures point to projection arithmetic/precision rather than grid geometry.

The archive contains the final output-only study metadata, fixtures, run specs, results, and logs. Converted weights and correctness tensor snapshots are excluded.
