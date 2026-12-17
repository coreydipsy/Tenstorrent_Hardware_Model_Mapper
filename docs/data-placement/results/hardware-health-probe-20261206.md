# Hardware health probe (2026-12-06)

A bounded, model-independent Metalium device-open probe was run before
launching another placement study:

```text
ttnn.open_device(device_id=0)
```

The probe failed during UMD topology discovery, before any model, tensor, or
placement code ran:

```text
Timed out waiting for ETH heartbeat on core e1-6 (NOC0) to advance
ETH core heartbeat check failed ... post code: 2040000
```

This reproduces the failure seen by the recent Llama 3.2 and Qwen2.5 joint
smokes on an independent single-device open. It is therefore a device/fabric
health issue, not evidence against any DRAM, L1, core-grid, or QKV candidate.
No device reset was attempted. Placement hardware validation should resume
only after the machine owner repairs or resets the affected Ethernet core and
the same probe succeeds.

On a later attempt, topology discovery completed once, but the first corrected
1x4 joint smoke failed during mesh setup on a different Ethernet core
(`e1-0`, also post code `2040000`). The model did not construct and no layer
or placement result was produced. The changing failed core confirms an
unstable fabric-health condition rather than a candidate-specific rejection.

The installed fabric diagnostic was also run under the hardware lock:

```text
test_system_health --gtest_filter=Cluster.ReportSystemHealth
```

It failed during the same topology-discovery heartbeat (`e1-0`, post code
`2040000`) before reporting system health. This independently confirms that
the problem is below the mapper and decoder layers.

## Additional read-only check

As a separate diagnostic, `tt-smi -s` was run without a device reset or
configuration change. It did not produce telemetry within 30 seconds and was
interrupted. The traceback showed the tool blocked while reading SMBus board
telemetry (`TTSMIBackend.get_smbus_board_info`), consistent with an unhealthy
device-management path but not itself a placement result. No `tt-smi` process
remains running.

## Host-side inventory and firmware check

The host currently exposes two PCIe Tenstorrent functions and two
`/dev/tenstorrent` device nodes. Both are identified by sysfs as `n300` cards
with the same installed versions: ARC `2.37.0.0`, Ethernet firmware `7.5.0`,
firmware bundle `19.5.0.0`, M3 app `5.12.0.0`, and TT-Flash `0.3.6.5`.
Thus the PCIe devices and firmware metadata are present; the failure occurs
when UMD tries to discover the internal Ethernet topology, before it can
enumerate the four-chip fabric behind the cards. `lspci` reports the
Tenstorrent kernel driver bound to both functions, and no accessible kernel
PCIe/AER error was present in the read-only log query.

`tt-smi --version` returns `4.0.0`, but both `tt-smi -s` and `tt-smi -ls`
stall while reading board telemetry. This makes the remaining diagnosis a
board-management/internal-fabric issue rather than a missing device node or a
mapper configuration issue. A reset or firmware recovery remains an operator
action and was not attempted.

## Reset recovery and mesh-open verification (2026-12-06)

After explicit authorization, the two enumerated N300 PCIe devices were reset
with `tt-smi -r 0 1` after confirming that no process held either device node
and that the shared hardware lock was available. The post-reset diagnostic
passed, including topology discovery and teardown. A direct `ttnn.open_device(0)`
check still failed because a one-node logical mesh does not match this
multi-chip physical graph; this is a mesh-setup mismatch, not a heartbeat
failure.

The repository's correct 1x4 path was then tested with the existing
`n300_2x2_count2_mesh_graph_descriptor.textproto` descriptor. It opened and
closed `MeshDevice(1x4 grid, 4 devices)` successfully. The six-link descriptor
failed on the machine's thin edge, while the count-2 descriptor succeeded.
This confirms that reset recovered the fabric and that descriptor selection,
not mapper placement, controls the 1x4 bring-up.
