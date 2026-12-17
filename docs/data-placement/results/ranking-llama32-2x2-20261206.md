# Multi-chip ranking pilot: Llama 3.2 1B on 2x2

This study was prepared to time all eight shape-driven residency candidates on
the four-chip `N150x4` mesh. The probe completed successfully, but both fresh
admission attempts stopped before model execution while Metalium discovered
the Ethernet fabric:

```
ETH core heartbeat check failed on device ASIC ID 9957416965,
ETH core e1-6 (NOC0), post code 2040000
```

Study directories:

- `/tmp/ranking-llama32-2x2-20261206-v1`
- `/tmp/ranking-llama32-2x2-20261206-v2`

The DRAM baseline therefore has no execution, placement, eager/trace, or
timing result for this ranking cell. No candidate was admitted and no timing
run was launched. This is classified as a hardware/fabric-health failure at
topology discovery, not as a placement or numerical failure. The earlier
shape-driven 2x2 execution studies remain the evidence for capability support;
this ranking comparison should be retried only after the Ethernet health issue
is resolved.
