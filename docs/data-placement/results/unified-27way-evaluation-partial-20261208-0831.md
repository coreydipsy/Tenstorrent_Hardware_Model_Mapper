# Five-model single-chip 27-policy evaluation

Frozen prediction file: `docs/data-placement/results/unified-27way-single-chip-predictions-20261208.json`  
Prediction SHA256: `7947b0c8f57a1eb07ed733c345dd422670fd1948df988e1df8d3fa4304079ee1`  
Performance admission: Execution, placement, eager/trace, timing reliability, and exact current S mapping are required. Strict DRAM-relative numerical admission is recorded separately and is not an eligibility gate here.

| Model | Prompt | Measured / 27 | Predicted winner (ms) | Measured winner (ms) | Regret | Spearman | Top-1 / Top-3 | DDD reduction | Always-IDI regret | Always-III regret | Random regret | Spread | Winner CV | Numerical gate (winner) |
| --- | ---: | ---: | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen2.5-1.5B | 128 | 13/27 | `r_l1__a_l1__m_l1` 16.986 | `r_l1__a_dram__m_l1` 16.197 | 2.66% | 0.632 | no / yes | 5.99% | 0.00% | 2.66% | 12.12% | 58.64% | 0.018 | pass |
| Qwen2.5-1.5B | 2048 | 13/27 | `r_l1__a_l1__m_l1` 17.278 | `r_auto__a_auto__m_l1` 17.165 | 0.67% | 0.687 | no / no | 2.20% | 0.21% | 0.67% | 10.41% | 53.62% | 0.008 | fail |
| Llama-3.2-1B | 128 | 12/27 | `r_l1__a_l1__m_l1` 30.961 | `r_l1__a_l1__m_l1` 12.298 | 0.00% | 0.392 | yes / yes | 4.58% | 0.78% | 0.00% | 2.44% | 4.58% | 0.016 | pass |
| Llama-3.2-1B | 2048 | 12/27 | `r_l1__a_l1__m_l1` 31.295 | `r_l1__a_dram__m_l1` 12.834 | 1.39% | 0.615 | no / yes | 2.45% | 0.00% | 1.39% | 1.92% | 3.96% | 0.012 | pass |
| Phi-3.5-mini-instruct | 128 | 8/27 | `r_l1__a_l1__m_l1` 26.639 | `r_l1__a_l1__m_l1` 27.186 | 0.00% | 0.905 | yes / yes | 2.87% | 0.09% | 0.00% | 1.60% | 3.09% | 0.003 | pass |
| Phi-3.5-mini-instruct | 2048 | 8/27 | `r_l1__a_l1__m_l1` 30.650 | `r_l1__a_l1__m_l1` 29.084 | 0.00% | 0.929 | yes / yes | 3.08% | 0.82% | 0.00% | 1.93% | 3.32% | 0.001 | pass |
| Llama-3.1-8B | 128 | 12/27 | `r_l1__a_l1__m_l1` 55.409 | `r_auto__a_l1__m_l1` 41.305 | 0.20% | 0.755 | no / no | 2.48% | 0.05% | 0.20% | 1.19% | 2.52% | 0.003 | pass |
| Llama-3.1-8B | 2048 | 12/27 | `r_l1__a_l1__m_l1` 56.746 | `r_l1__a_dram__m_l1` 42.684 | 0.35% | 0.818 | no / yes | 2.76% | 0.00% | 0.35% | 1.42% | 2.76% | 0.001 | pass |
| Qwen2.5-7B | 128 | 8/27 | `r_l1__a_l1__m_l1` 36.015 | `r_l1__a_l1__m_l1` 36.820 | 0.00% | 0.762 | yes / yes | 3.96% | 0.25% | 0.00% | 1.92% | 3.96% | 0.001 | pass |
| Qwen2.5-7B | 2048 | 8/27 | `r_l1__a_l1__m_l1` 36.600 | `r_l1__a_dram__m_l1` 38.347 | 0.37% | 0.810 | no / yes | 2.34% | 0.00% | 0.37% | 1.28% | 2.93% | 0.005 | pass |

Complete 27-way cells: 0/10. Mean regret across available measured subsets: 0.56%; mean Spearman: 0.730.

Numerical status is reported separately; a DRAM-relative strict failure does not remove a reliably executed, exact-mapping timing from the performance-only ranking.
Top-1/Top-3 compare the predicted ranking to the measured winner; winner CV is sample standard deviation divided by sample mean. Random regret is the uniform expected regret over the measured eligible set.

Measurement note: Historical timing studies were completed before the frozen current-model predictions. Rows are reusable only when per-role observed layout/grid/program, workload and runtime identity match. This retrospective replay is not a prospective blind test.
