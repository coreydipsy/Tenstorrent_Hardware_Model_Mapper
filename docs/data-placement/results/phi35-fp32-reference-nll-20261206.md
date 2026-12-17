# Phi-3.5-mini independent FP32 reference (2026-12-06)

The local Hugging Face Phi-3.5-mini checkpoint was evaluated in FP32 on CPU
using the same four fixed prompt sequences used by the other reference runs.
Only target-token NLL trajectories are retained.

| Sequence limit | Tokens | Average NLL | Perplexity |
|---:|---:|---:|---:|
| 128 | 127 | 0.414102 | 1.513011 |
| 256 | 255 | 0.235382 | 1.265392 |
| 768 | 767 | 0.079944 | 1.083227 |
| 1536 | 1535 | 0.040439 | 1.041267 |
| pooled | 2684 | 0.087930 | 1.091912 |

These are independent reference values, not DRAM ground truth. Paired TTNN
DRAM and L1 runs on the same sequences are still required for a quality
comparison.
