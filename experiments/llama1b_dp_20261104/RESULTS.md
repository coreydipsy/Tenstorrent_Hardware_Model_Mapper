# Llama 1B DP results

Forced host sampling. Median aggregate decode throughput; three successes required per plan.
Selection estimates prefill plus decode; best measured is restricted to this candidate set. Batch 128 has one supported plan.

| Batch | Complete plans | AUTO mesh / DP | AUTO tok/s | Best mesh / DP | Best tok/s | AUTO gap |
|---|---:|---|---:|---|---:|---:|
| 1 | 4/4 | 1x1 / DP1 | 84.35 | 1x1 / DP1 | 84.35 | 0.00 |
| 2 | 6/6 | 1x1 / DP2 | 134.04 | 1x1 / DP1 | 167.87 | 20.15 |
| 4 | 7/7 | 1x1 / DP4 | 183.90 | 1x1 / DP1 | 327.46 | 43.84 |
| 8 | 7/7 | 1x1 / DP4 | 350.08 | 1x1 / DP1 | 654.39 | 46.50 |
| 16 | 7/7 | 1x1 / DP4 | 685.03 | 1x1 / DP1 | 1214.84 | 43.61 |
| 32 | 7/7 | 1x1 / DP4 | 1255.59 | 1x4 / DP1 | 2099.46 | 40.19 |
| 64 | 3/3 | 1x1 / DP4 | 2134.86 | 1x1 / DP2 | 2883.93 | 25.97 |
| 128 | 1/1 | 1x1 / DP4 | 3104.99 | 1x1 / DP4 | 3104.99 | 0.00 |
