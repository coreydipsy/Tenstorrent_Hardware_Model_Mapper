# Qwen2.5-7B 1x4 joint smoke: hardware-health stop (2026-12-06)

The profile-free joint smoke was prepared with the local
`/home/corey/models/Qwen2.5-7B` checkpoint, batch 1, DP 1, trace mode, host
sampling, and the standard 128-token workload. It did not reach model
construction or placement execution.

Metalium failed while opening the four-device mesh:

```text
ETH core heartbeat check failed on device ... e1-6 (NOC0)
post code: 2040000
Timed out waiting for ETH heartbeat
```

This is the same fabric-health failure previously observed in the Llama 3.2
2x2 retry. It is not evidence that Qwen2.5 placement, the joint selector, or
any local candidate is unsupported. No numerical, eager/trace, or memory
placement result is recorded for this attempt; rerun after the hardware
heartbeat is healthy.

