# Qwen2.5-1.5B 2×2 baseline blocker (27 November 2026)

The serial capability queue completed the 2×2 four-chip hardware probe, then
stopped during the first 128-token **DRAM baseline** trajectory. No L1 candidate
ran, and no 2×2 calibration or profile was created. The installed Metalium
runtime reported a fabric routing failure while constructing a reduce-scatter
program:

> Could not find any forwarding direction from src (M0, D2) to dst (M0, D1)

This was not the recognized Ethernet heartbeat timeout, so the bounded retry
policy correctly did not retry it. The queue stopped before Qwen2.5-7B jobs.
The 1×4 direct-L1 diagnostic remains independent of this 2×2 baseline failure.
The 2×2 execution path needs a working baseline fabric/collective configuration
before local-placement admission can be interpreted on that topology. No
numerical or performance gates were changed.

The compact [failure archive](direct-l1-qwen15-2x2-baseline-failure-20261127.tar.gz)
contains the probe, manifest, prompt, failed run state/spec/result, and log,
without weights or converted tensor caches. SHA-256:
`467a42e39ece5a3179e49cdad8f64078ba2dd35b17bdaaabf40f9985e44480af`.
