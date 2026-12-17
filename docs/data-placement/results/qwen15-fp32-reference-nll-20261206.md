# Qwen2.5-1.5B independent FP32 reference (2026-12-06)

The new `reference_teacher_forced_nll.py` utility evaluated four fixed prompt
sequences with the local Hugging Face checkpoint in FP32 on CPU. It retains
only target-token NLLs and is independent of TTNN placement and kernels.

| Sequence limit | Tokens | Average NLL | Perplexity |
|---:|---:|---:|---:|
| 128 | 127 | 0.433726 | 1.542996 |
| 256 | 255 | 0.233433 | 1.262928 |
| 768 | 767 | 0.077863 | 1.080975 |
| 1536 | 1535 | 0.039100 | 1.039874 |
| pooled | 2684 | 0.087313 | 1.091238 |

These are independent reference values, not yet a paired DRAM/L1 quality
comparison. The next numerical step is to run the same token sequences through
the TTNN DRAM and L1 decoders and use the streaming evaluator to compare both
against this reference. DRAM remains a comparator rather than ground truth.
