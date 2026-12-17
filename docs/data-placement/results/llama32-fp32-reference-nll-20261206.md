# Llama 3.2 1B independent FP32 reference (2026-12-06)

Using the same four fixed prompt sequences as the Qwen reference study, the
local Hugging Face Llama 3.2 1B checkpoint was evaluated in FP32 on CPU. Only
target-token NLL trajectories are retained.

| Sequence limit | Tokens | Average NLL | Perplexity |
|---:|---:|---:|---:|
| 128 | 127 | 0.469474 | 1.599153 |
| 256 | 255 | 0.260426 | 1.297483 |
| 768 | 767 | 0.091443 | 1.095754 |
| 1536 | 1535 | 0.048457 | 1.049650 |
| pooled | 2684 | 0.100801 | 1.106057 |

These independent values are not DRAM ground truth. They are the reference
against which paired TTNN DRAM and L1 token sequences should be compared.
