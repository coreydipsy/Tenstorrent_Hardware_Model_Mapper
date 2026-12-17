# Qwen2.5-1.5B width-sharded core-selection pilot (2026-12-07)

## Scope and method

This is a single-chip, batch-1 decode study at prompt length 128 (127 timed decode iterations), using host sampling and a fixed recorded token trajectory. It compares the new analytical selector, the previous largest-feasible-grid policy, and two additional feasible grids per role, plus DRAM and L1-interleaved full-decoder references. Every candidate uses the same checkpoint, mesh, cross-chip placement, prompt, precision policy, and eager/trace harness. The run identity and per-candidate evidence are in the adjacent machine-readable JSON; the full resumable artifacts remain local under `experiments/placement_throughput/block_hardware_results/qwen15-1x1-width-grid-20261207/` and are intentionally not committed because they include large tensor snapshots.

The reported grid choice minimizes the current analytical estimate over all enumerated feasible grids. Hardware timings sample only four grids for residual, four for MLP, and four of twelve for attention; regret is therefore relative to the sampled fastest grid, not the entire legal set.

## Measurements

TPOT values are medians. `change vs largest` is selected-grid median divided by largest-grid median minus one; positive means the analytical choice was slower than the previous heuristic. The measured grid spread uses the fastest and slowest sampled S medians. Numerical checks compare to the existing DRAM run only as a comparator; they do not establish DRAM as ground truth.

| Role | Legal grids | Analytical | Largest | Sampled fastest | Selected regret vs sampled fastest | Change vs largest | Sampled S spread | Numerical status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Residual | 29 | 1×1 | 8×6 | 8×6 | 2.44% | +2.44% slower | 2.44% | All 4 sampled grids strict-pass; eager/trace exact |
| MLP | 4 | 2×4 | 8×1 | 4×2 | 0.54% | +0.35% slower | 11.99% | All 4 execute and eager/trace match, but all fail the unchanged DRAM-relative strict gate identically (PCC 0.998925, NRMSE 0.038991) |
| Attention | 12 | 4×4 | 8×2 | 8×2 | 0.88% | +0.88% slower | 65.30% | All 4 execute and eager/trace match, but all fail the unchanged DRAM-relative strict gate identically (PCC 0.998442, NRMSE 0.055805) |

Additional references: residual DRAM TPOT 17.094 ms and L1-interleaved 17.050 ms; MLP DRAM 17.202 ms and L1-interleaved 16.691 ms; attention DRAM 17.202 ms and L1-interleaved 18.124 ms. MLP/attention S timing is diagnostic only and is not an eligible optimizer ranking result.

The residual 1×1 selected grid had the broadest within-grid range (17.412–18.713 ms over five repetitions); its 1.301 ms range exceeds the complete 0.416 ms spread between candidate medians. Thus the observed 2.44% residual “regret” is within run variability and should be treated as an effective tie, not evidence that the larger grid is reliably better. Other residual ranges were 0.441 ms (2×1), 0.656 ms (2×6), and 0.266 ms (8×6).

## Numerical-failure attribution

For each role, every sampled S grid has the same reported strict-comparison result, not a grid-dependent trend. MLP first fails at `logits/128`; attention first fails at `cache/128/5/v`. A diagnostic replay of each candidate is bit-exact between its own eager and trace outputs. This points to numerical differences in the existing S role execution path/program/precision relative to DRAM, rather than a numerical effect introduced by choosing one of the tested grids. It does not prove which kernel arithmetic causes the discrepancy, nor does it establish quality; an independent reference is still needed. Strict thresholds were not changed and those candidates remain ineligible.

## TTNN execution mapping audit

The mapper constructs `MatmulMultiCoreReuseMultiCast1DProgramConfig` with the selected grid, `per_core_M=1`, `per_core_N=N_tiles/grid_cores`, and `mcast_in0=True`; it also uses that grid for the width-sharded input/output memory configs. The installed TTNN factory confirms that the program rectangle is anchored at the active grid origin, work is enumerated row-major, N blocks are assigned by `output_idx_x`, and sharded input0 uses sender cores plus multicast receivers. For this single-token decode geometry, the tested divisible grids give one output block per active core, so the intended active count equals the grid area.

There is an existing catch path: on a specific circular-buffer/L1-overlap error, MLP and attention retry `ttnn.linear` with `program_config=None`. The study observer records storage layout and the selected plan, but not whether this fallback occurred or the actual fallback compute grid. Therefore the recorded requested storage grids are verified, but program identity/fallback is not fully verified in this historical run. A new observer now records requested program fields, explicit invocation counts, and the fallback count/reason; it reports the actual compute grid as unknown after fallback because TTNN does not expose its internal default mapping through this path. This adds observability only; the hardware rerun is pending access to the shared lock. No fallback frequency can be inferred from the old logs because TTNN logging was disabled.

## What the pilot establishes and does not

- It exercises a real cost-based grid selector in all three existing S role paths; it is no longer a “choose largest legal grid” implementation.
- Within the sampled grid subsets, the selected-grid medians are within 2.44% of the sampled fastest medians. But the new selection is slower than the previous largest-grid choice for all three roles in these samples. It has not demonstrated a performance improvement over that baseline.
- The analytical model’s residual rank correlation is −0.20 despite a tiny candidate spread; this is not meaningful evidence of useful ranking power under the measured variability. MLP is 0.447 and attention 0.80, but those measurements are numerical diagnostics, not eligible-plan ranking evidence.
- The study does not demonstrate strict numerical eligibility for MLP or attention S, nor generalization beyond Qwen2.5-1.5B on N150.
- The model’s assumptions (including effective L1 bandwidth, logical Manhattan routing, route-union multicast, and conversion launch cost) are documented in the source module. No decoder timing, grid timing, rank or winner was used to fit a coefficient.

## Next steps

1. With the shared lock available, rerun a small matched subset with the new observer to establish explicit versus fallback program use and actual compute mapping.
2. Close numerical attribution with an independent FP32/teacher-forced reference for MLP and attention; do not use DRAM as ground truth or loosen gates.
3. Revisit the derivation where source behavior demonstrates a missing term. Keep hardware-documented parameters, independent microbenchmarks for unavailable properties, and analytic assumptions distinct. Freeze predictions before new measurements.
4. Only after the mapping and cost method are frozen, validate on a second single-chip model with different local dimensions and legal grids.

## Analytical prediction freeze (2026-12-08, before the next hardware run)

The original pilot predictions and measurements above are preserved unchanged. A source-derived update corrected the NoC estimator decomposition: the installed estimator gives 64 B in 450 cycles and 4096 B in 616 cycles, so the model now separates the affine payload slope (24.289 B/cycle) from the 447.365-cycle intercept instead of using the 4096-byte average rate and then adding the 64-byte latency again. This correction comes only from the NoC estimator points; no decoder or candidate-grid timing was consulted.

The next-run prediction artifact is [`qwen15-1x1-width-core-predictions-v3-20261208.json`](qwen15-1x1-width-core-predictions-v3-20261208.json). Under that model, residual selects 6×8 (a cost tie with 8×6), MLP selects 2×4, and attention selects 4×4. Relative to the largest grid, the analytical cost differences are 0.00%, 0.32%, and 3.26%, respectively. These are **predicted cost differences**, not measured speedups. Earlier pilot measurements already existed and were known when this prediction was frozen, so it is not a blind holdout. The timing values were not used by the calculation or the NoC parameter update; v3 must be judged on the next source-matched run. The model still uses a provisional L1 service ceiling, logical route approximation, and no SFPU rate for residual; absolute cost and the residual ranking are not validated. The earlier pre-correction freeze remains as v2 so both prediction generations can be audited.

The NOC curve regression test checks that the affine expression reconstructs both source points. The focused host suite after this change passes 36 tests and 77 subtests. The shared hardware lock remains owned by `abhi` and is not writable by `corey`; therefore no source-matched grid execution has been launched to check actual/fallback program mapping since adding the observer. The next valid comparison must freeze its prediction artifact first, then acquire the shared lock and measure.
