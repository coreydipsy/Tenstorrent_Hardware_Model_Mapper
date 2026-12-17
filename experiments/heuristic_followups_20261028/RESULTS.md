# Heuristic follow-up results

Fresh runs only. Three successful repetitions are required per configuration. Timed-phase proxy = batch × TTFT + (decode steps − 1) × TPOT; excludes compilation and first decode step.

| Model | Sampling | Case | Objective | Successful/resolved | Meshes | Median TTFT ms | Median TPOT ms | Median timed-phase ms |
|---|---|---|---|---:|---|---:|---:|---:|
| llama1b | host | short | memory_first | 3/3 | 1x1 | 20.290 | 11.740 | 1511.270 |
| llama1b | host | short_long_output | memory_first | 3/3 | 1x1 | 20.570 | 11.830 | 6065.700 |
| llama1b | host | medium | memory_first | 3/3 | 1x1 | 93.950 | 12.430 | 1672.340 |
| llama1b | host | long | memory_first | 3/3 | 1x1 | 488.840 | 12.920 | 2131.460 |
| llama1b | host | very_long | memory_first | 3/3 | 1x1 | 1350.830 | 13.850 | 3109.850 |
| llama1b | host | long_short_output | memory_first | 3/3 | 1x1 | 1350.420 | 13.870 | 1780.710 |
| llama1b | host | batch4 | memory_first | 3/3 | 1x1 | 91.470 | 13.130 | 2033.230 |
| qwen | default | short | memory_first | 3/3 | 1x1 | 67.750 | 37.970 | 4889.000 |
| qwen | default | short_long_output | memory_first | 3/3 | 1x1 | 67.430 | 37.780 | 19372.910 |
| qwen | default | medium | memory_first | 3/3 | 1x1 | 622.350 | 39.000 | 5573.240 |
| qwen | default | long | memory_first | 3/3 | 1x1 | 2875.770 | 39.980 | 7953.230 |
| qwen | default | very_long | memory_first | 3/3 | 1x1 | 6795.800 | 41.130 | 12031.020 |
| qwen | default | long_short_output | memory_first | 3/3 | 1x1 | 6806.270 | 41.170 | 8082.210 |
| qwen | default | batch4 | memory_first | 3/3 | 1x1 | 625.900 | 39.750 | 7547.450 |
| qwen | default | short | max_tp | 3/3 | 2x2 | 50.020 | 29.930 | 3851.130 |
| qwen | default | short_long_output | max_tp | 3/3 | 2x2 | 51.060 | 30.020 | 15391.280 |
| qwen | default | medium | max_tp | 3/3 | 2x2 | 401.520 | 30.520 | 4277.200 |
| qwen | default | long | max_tp | 3/3 | 2x2 | 1773.060 | 31.560 | 5781.180 |
| qwen | default | very_long | max_tp | 3/3 | 2x2 | 4068.640 | 31.920 | 8127.790 |
| qwen | default | long_short_output | max_tp | 3/3 | 2x2 | 4069.890 | 32.030 | 5062.820 |
| qwen | default | batch4 | max_tp | 3/3 | 2x2 | 406.590 | 31.180 | 5587.660 |
