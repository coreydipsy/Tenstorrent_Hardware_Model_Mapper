# Post-reset Llama 3.2 1B 1x4 capability admission (2026-12-06)

The Llama 3.2 1B checkpoint was admitted on the recovered four-device 1x4
mesh using the count-2 Boromir descriptor and the unchanged capability-study
gates.

| Outcome | Count | Meaning |
|---|---:|---|
| Strict execution/placement/eager-trace pass | 12 | Eligible under the existing strict path |
| Execution/placement pass with numerical discrepancy | 6 | Retained for independent-reference quality analysis |
| Execution/placement pass with trace discrepancy | 1 | Trace behavior needs separate investigation |
| Geometry or hardware failure | 0 | No candidate failed to execute |

All 19 candidates executed and matched their requested memory placement. The
strict passes include all ordinary residency combinations, both width override
programs, residual-auto, and the DRAM-QKV attention variants.

The six numerical-discrepancy candidates had minimum PCC values from 0.9668 to
0.9759 and maximum NRMSE values from 0.2207 to 0.2589 relative to DRAM. The
trace-discrepancy candidate was `r_dram__a_dram__m_auto`; it executed and
matched placement, but its trace comparison failed while eager execution ran.
These are not classified as placement failures, and no thresholds were
relaxed.

Raw per-layer results are retained in the ignored generated directory:
`experiments/placement_throughput/generated/post-reset-llama32-1x4-20261206/`.
