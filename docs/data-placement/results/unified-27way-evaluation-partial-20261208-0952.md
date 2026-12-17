# Live partial result: unified 27-policy single-chip evaluation

> Partial snapshot captured 2026-12-08 09:52 CET while the serial five-model current-S hardware queue was still running. This is diagnostic, not the final five-model result. Successful exact-mapping execution qualifies a candidate for performance analysis; strict numerical admission is reported separately.

Frozen prediction SHA-256: 7947b0c8f57a1eb07ed733c345dd422670fd1948df988e1df8d3fa4304079ee1  
Performance admission: Execution, placement, eager/trace, timing reliability, and exact current S mapping are required. Strict DRAM-relative numerical admission is recorded separately and is not an eligibility gate here.

| Model | Prompt | Performance rows | Predicted winner | Measured winner | Regret | Spearman | DDD improvement | Spread | Strictly admitted rows | Winner strict? |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|:---:|
| Qwen2.5-1.5B | 128 | 13/27 | r_l1__a_l1__m_l1 (16.99) | r_l1__a_dram__m_l1 (16.20) | 2.66% | 0.632 | 5.99% | 58.64% | 9/13 | yes |
| Qwen2.5-1.5B | 2048 | 13/27 | r_l1__a_l1__m_l1 (17.28) | r_auto__a_auto__m_l1 (17.17) | 0.67% | 0.687 | 2.20% | 53.62% | 9/13 | no |
| Llama-3.2-1B | 128 | 27/27 | r_l1__a_l1__m_l1 (30.96) | r_l1__a_l1__m_l1 (12.30) | 0.00% | 0.289 | 4.58% | 7.26% | 12/27 | yes |
| Llama-3.2-1B | 2048 | 27/27 | r_l1__a_l1__m_l1 (31.30) | r_l1__a_dram__m_l1 (12.83) | 1.39% | 0.272 | 2.45% | 6.27% | 12/27 | yes |
| Phi-3.5-mini-instruct | 128 | 8/27 | r_l1__a_l1__m_l1 (26.64) | r_l1__a_l1__m_l1 (27.19) | 0.00% | 0.905 | 2.87% | 3.09% | 8/8 | yes |
| Phi-3.5-mini-instruct | 2048 | 8/27 | r_l1__a_l1__m_l1 (30.65) | r_l1__a_l1__m_l1 (29.08) | 0.00% | 0.929 | 3.08% | 3.32% | 8/8 | yes |
| Llama-3.1-8B | 128 | 27/27 | r_l1__a_l1__m_l1 (55.41) | r_l1__a_l1__m_auto (41.20) | 0.44% | 0.767 | 2.73% | 4.16% | 18/27 | no |
| Llama-3.1-8B | 2048 | 27/27 | r_l1__a_l1__m_l1 (56.75) | r_l1__a_dram__m_l1 (42.68) | 0.35% | 0.728 | 2.76% | 3.41% | 18/27 | yes |
| Qwen2.5-7B | 128 | 8/27 | r_l1__a_l1__m_l1 (36.02) | r_l1__a_l1__m_l1 (36.82) | 0.00% | 0.762 | 3.96% | 3.96% | 8/8 | yes |
| Qwen2.5-7B | 2048 | 8/27 | r_l1__a_l1__m_l1 (36.60) | r_l1__a_dram__m_l1 (38.35) | 0.37% | 0.810 | 2.34% | 2.93% | 8/8 | yes |

At this snapshot, 4/10 model/prompt cells had all 27 performance-eligible candidates. Aggregate partial-subset regret and Spearman are not final metrics.

### Complete cells at this snapshot

- **Llama-3.1-8B:** both prompt lengths have 27/27 exact-mapping performance rows. At P=128 the predicted III plan has 0.439% regret and Spearman 0.767; measured winner r_l1__a_l1__m_auto has a strict numerical discrepancy. At P=2048 regret is 0.345%, Spearman 0.728, and the measured winner r_l1__a_dram__m_l1 passes the strict gate. DDD speedup is 2.73% and 2.76%; candidate spreads are 4.16% and 3.41%.
- **Llama-3.2-1B:** both prompt lengths have 27/27 exact-mapping performance rows. At P=128 the predicted and measured winner is III with 0% regret; at P=2048 measured r_l1__a_dram__m_l1 beats predicted III by 1.394% regret. Spearman is 0.289/0.272. DDD speedup is 4.58%/2.45%; candidate spreads are 7.26%/6.27%. All 27 candidates are strict-admitted at both prompts. Predicted absolute latency (~31 ms) is much higher than measured (~12 ms), a visible model error that must be reported, not fitted away.

The historical hardware timing studies predate the frozen model predictions, so this is a retrospective evaluation rather than a prospective blind test. Incomplete rows remain marked as such in the JSON.
