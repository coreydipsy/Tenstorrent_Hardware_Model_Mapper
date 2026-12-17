# Qwen2.5-1.5B 1x4 27-way admission: intermittent fabric block

The post-reset ordinary baseline passed at prompt lengths 128 and 2048 in
record, eager, and trace modes. A full 27-way admission was then started with
the same paper-matched runtime, descriptor, batch, and trace settings.

The study reached five basic candidates before the stock runtime repeatedly
failed during topology discovery on ASIC `14252384261`, Ethernet core `e4-0`:

```text
ETH core heartbeat check failed ... post code: 2040000
```

Preserved evidence under
`block_hardware_results/qwen15-1x4-27way-20261207-postreset-v3/` contains the
probe, both baseline records, 17 successful candidate eager/trace records, and
the exact failed run. The successful partial candidates are:

```text
r_dram__a_dram__m_dram
r_dram__a_dram__m_l1
r_dram__a_l1__m_dram
r_dram__a_l1__m_l1
r_l1__a_dram__m_dram
```

This is a temporary infrastructure block, not a placement exclusion. Stock
physical discovery and system-health probes passed immediately after the
failure, confirming that the issue is intermittent. The study is intentionally
not promoted to a complete 27-way cell and no latency ranking is inferred from
the partial results.
