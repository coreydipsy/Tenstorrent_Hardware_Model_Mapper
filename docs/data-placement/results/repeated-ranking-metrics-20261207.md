# Repeated local-placement ranking metrics

This report is generated from the completed repeated residency studies. The
existing analytical predictions in each `*.predictions.json` artifact are read
without refitting or changing the cost model. Timing uses the final
`Average speed` value from each successful decoder invocation; failed attempts
remain in the study logs but are excluded from measured ranking.

`Improvement vs DRAM` is positive when the measured candidate is faster than
the original all-DRAM candidate. `Spread` is `(slowest median / fastest median)
- 1`. Top-3 accuracy means the predicted top candidate is within the measured
top three; the full predicted/measured top-three lists are retained in each
study's `summary.json`.

| Study | Measured top-1 | Predicted top-1 | Spearman ρ | Top-1 | Top-3 | Spread | Winner vs DRAM |
| --- | --- | --- | ---: | :---: | :---: | ---: | ---: |
| Gemma 3 27B 2×2 | `r_l1__a_l1__m_l1` | `r_dram__a_dram__m_dram` | 0.133 | no | no | 2.88% | 2.80% faster |
| Llama 3.1 8B 1×1 | `r_l1__a_l1__m_l1` | `r_l1__a_dram__m_l1` | 0.655 | no | yes | 3.58% | 2.56% faster |
| Llama 3.1 8B 1×4 | `r_l1__a_l1__m_l1` | `r_l1__a_dram__m_l1` | 0.754 | no | yes | 5.35% | baseline not tested |
| Llama 3.2 1B 1×1 | `r_l1__a_l1__m_l1` | `r_l1__a_dram__m_l1` | 0.528 | no | yes | 4.22% | 2.78% faster |
| Llama 3.2 1B 1×4 | `r_l1__a_l1__m_l1` | `r_l1__a_dram__m_l1` | 0.552 | no | yes | 4.27% | 0.26% faster |
| Phi 3.5 mini 1×1 | `r_l1__a_l1__m_l1` | `r_l1__a_dram__m_l1` | 0.426 | no | yes | 3.09% | 2.76% faster |
| Phi 3.5 mini 1×4 | `r_l1__a_l1__m_l1` | `r_l1__a_dram__m_l1` | 0.258 | no | yes | 4.00% | 3.84% faster |
| Qwen 2.5 7B 1×1 | `r_dram__a_dram__m_l1` | `r_l1__a_dram__m_l1` | 0.258 | no | yes | 2.57% | 2.50% faster |
| Qwen 2.5 7B 1×4 | `r_l1__a_dram__m_l1` | `r_l1__a_dram__m_l1` | 0.630 | yes | yes | 3.84% | 2.91% faster |
| Qwen 2.5 7B 2×2 | `r_l1__a_l1__m_l1` | `r_dram__a_dram__m_dram` | −0.096 | no | no | 3.97% | 2.35% faster |

The table shows why regret alone is insufficient: most cells have a narrow
2.5–4.3% candidate spread, while selector rank correlation varies widely.
The current analytical model is retained as a baseline; these results motivate
adding measured grid/program terms rather than silently refitting the existing
coefficients.

## Core-grid and program candidate expansion

`block_execution.program_candidates()` now exposes every shape-valid MLP and
attention grid/block tuple produced by the existing pure geometry helpers.
The API is intentionally separate from the eight residency candidates and
does not change default selection. Each returned candidate encodes its grid and
matmul blocks in its name and policy, so future hardware probes can measure
these tuples and feed them into ranking without losing alternatives.

Host tests cover both MLP and attention enumeration. Runtime admission remains
the authority: geometry enumeration is not a claim that a TTNN program will
compile or fit all live buffers.

