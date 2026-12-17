# Post-reset Llama 3.1 8B 2x2 joint smoke (2026-12-06)

This focused smoke exercised the profile-free joint selector with
`FORCE_MESH=2x2`, shape-driven local candidates enabled, and the recovered
count-2 Boromir descriptor. The selector completed before device open and
ranked `(2,2), TP=4, DP=1` with `r_l1__a_dram__m_l1` as the local policy.

The hardware cell is temporarily blocked by infrastructure health, not by
placement. The first invocation initially exposed a runtime-output permission
problem: Metalium attempted to write its physical-coordinate mapping below
`/home/abhi/tt-metal/generated`. The retry used a writable runtime shim at
`/tmp/corey-tt-runtime` pointing to the installed Metalium tree, so this setup
issue was removed without changing repository sources.

Five serial attempts were then made under `/tmp/tt-metal-mapper-hw.lock`.
Every attempt failed during topology discovery before model construction with
the same error:

```text
ETH core heartbeat check failed on device ASIC ID: 9957416965,
ETH core e1-6 (NOC0), post code: 2040000
```

No attention, MLP, residual, allocation, eager, trace, or numerical code ran;
therefore this cell contributes no placement failure. The original and four
retry logs are retained alongside this report. The cell should be revisited
after fabric health recovers, while independent 1x4 and host validation can
continue.
