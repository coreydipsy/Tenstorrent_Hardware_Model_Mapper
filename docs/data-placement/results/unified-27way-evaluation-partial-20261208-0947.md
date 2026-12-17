# Live partial result: unified 27-policy single-chip evaluation

> Partial snapshot captured 2026-12-08 09:47 CET while the serial current-S hardware queue was still running. This is diagnostic, not the final five-model result. The evaluator preserves strict numerical status separately from performance eligibility.

Frozen prediction SHA-256: `7947b0c8f57a1eb07ed733c345dd422670fd1948df988e1df8d3fa4304079ee1`  
Performance admission: Execution, placement, eager/trace, timing reliability, and exact current S mapping are required. Strict DRAM-relative numerical admission is recorded separately and is not an eligibility gate here.

| Model | Prompt | Performance rows | Predicted winner | Measured winner | Regret | Spearman | DDD improvement | Spread | Strictly admitted rows |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B | 128 | 13/27 | `r_l1__a_l1__m_l1` (16.99) | `r_l1__a_dram__m_l1` (16.20) | 2.66% | 0.632 | 5.99% | 58.64% | 9/13 |
| Qwen2.5-1.5B | 2048 | 13/27 | `r_l1__a_l1__m_l1` (17.28) | `r_auto__a_auto__m_l1` (17.17) | 0.67% | 0.687 | 2.20% | 53.62% | 9/13 |
| Llama-3.2-1B | 128 | 12/27 | `r_l1__a_l1__m_l1` (30.96) | `r_l1__a_l1__m_l1` (12.30) | 0.00% | 0.392 | 4.58% | 4.58% | 12/12 |
| Llama-3.2-1B | 2048 | 12/27 | `r_l1__a_l1__m_l1` (31.30) | `r_l1__a_dram__m_l1` (12.83) | 1.39% | 0.615 | 2.45% | 3.96% | 12/12 |
| Phi-3.5-mini-instruct | 128 | 8/27 | `r_l1__a_l1__m_l1` (26.64) | `r_l1__a_l1__m_l1` (27.19) | 0.00% | 0.905 | 2.87% | 3.09% | 8/8 |
| Phi-3.5-mini-instruct | 2048 | 8/27 | `r_l1__a_l1__m_l1` (30.65) | `r_l1__a_l1__m_l1` (29.08) | 0.00% | 0.929 | 3.08% | 3.32% | 8/8 |
| Llama-3.1-8B | 128 | 27/27 | `r_l1__a_l1__m_l1` (55.41) | `r_l1__a_l1__m_auto` (41.20) | 0.44% | 0.767 | 2.73% | 4.16% | 18/27 |
| Llama-3.1-8B | 2048 | 27/27 | `r_l1__a_l1__m_l1` (56.75) | `r_l1__a_dram__m_l1` (42.68) | 0.35% | 0.728 | 2.76% | 3.41% | 18/27 |
| Qwen2.5-7B | 128 | 8/27 | `r_l1__a_l1__m_l1` (36.02) | `r_l1__a_l1__m_l1` (36.82) | 0.00% | 0.762 | 3.96% | 3.96% | 8/8 |
| Qwen2.5-7B | 2048 | 8/27 | `r_l1__a_l1__m_l1` (36.60) | `r_l1__a_dram__m_l1` (38.35) | 0.37% | 0.810 | 2.34% | 2.93% | 8/8 |

At this snapshot, 2/10 model/prompt cells had all 27 performance-eligible candidates. Mean regret and Spearman over partial candidate subsets are not final metrics.

The complete 27/27 coverage for Llama-3.1-8B at both prompt lengths includes successful execution and exact mapping checks for all policies. Some of those rows fail the separate strict DRAM-relative numerical gate; they remain in this performance-only table and are visibly counted in the final column.

Machine-readable source: adjacent JSON. The active queue continues to fill remaining exact-mapping S rows for other models.
