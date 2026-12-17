# Mixed-role shape-driven sweep: Qwen2.5-1.5B on 1x4

This focused study was prepared against the current `data-placement` source
snapshot to exercise the newly exposed mixed-role shape-driven candidates:

- `r_dram__a_auto__m_dram`
- `r_dram__a_auto__m_auto`
- `r_auto__a_dram__m_dram`
- `r_auto__a_dram__m_auto`
- `r_auto__a_auto__m_dram`

The all-DRAM baseline was included for every admission length. The probe passed
on `N150x4`. The baseline also passed at prompt length 128. At prompt length
2048, the run stopped during device topology discovery before model execution:

```text
ETH core heartbeat check failed on device ASIC ID: 9957417118,
ETH core e1-6 (NOC0), post code: 2040000
```

A fresh retry reproduced the same failure class (ASIC ID changed, same ETH
core/post code). Therefore this study provides no candidate execution result;
the failure is classified as a device-health/fabric-topology failure, not an
L1 capacity, kernel, numerical, or placement failure. The harness correctly
refused to continue after the baseline failure.

The source implementation and host tests remain valid; rerun this study in a
fresh directory after the 1x4 fabric has recovered. Do not promote or reject
any mixed-role candidate from this partial run.
