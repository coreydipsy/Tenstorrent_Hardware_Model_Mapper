# Hardware health retry record (2026-12-06)

The requested retry policy was applied to the independent fabric diagnostic,
under `/tmp/tt-metal-mapper-hw.lock`. No other process was terminated and no
device reset was attempted. The command was:

```text
/home/abhi/tt-metal/build_Release/test/tt_metal/tt_fabric/test_system_health \
  --gtest_filter=Cluster.ReportSystemHealth --gtest_color=no
```

Five attempts were made with a five-second delay between attempts. Full logs
are retained in:

```text
experiments/placement_throughput/generated/hardware-health-retry-20261206/
```

| Attempt | Result | Failed core | Post code |
|---:|---|---|---:|
| 1 | failed during cluster construction | `e1-0` | `2040000` |
| 2 | failed during cluster construction | `e1-6` | `2040000` |
| 3 | failed during cluster construction | `e1-0` | `2040000` |
| 4 | failed during cluster construction | `e1-0` | `2040000` |
| 5 | failed during cluster construction | `e1-0` | `2040000` |

The changing Ethernet core and failure before model/device-mesh construction
identify a temporary fabric-health block, not a placement or numerical result.
The affected hardware cell is temporarily blocked and should be revisited
with the same five-attempt policy after the machine owner restores fabric
health. In the meantime, host validation, independent-reference preparation,
matrix bookkeeping, and other non-device work remain valid and can proceed.
