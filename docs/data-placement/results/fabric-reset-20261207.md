# Fabric reset checkpoint (2026-12-07)

## Action

After confirming no active `/dev/tenstorrent` users and acquiring
`/tmp/tt-metal-mapper-hw.lock`, the approved warm reset was run:

```bash
flock -w 30 /tmp/tt-metal-mapper-hw.lock timeout 180s \
  /usr/local/bin/tt-smi --reset 0 1
```

The command returned `0`. Raw diagnostics are preserved locally under
`experiments/placement_throughput/results/fabric-reset-20261207T183446Z/`;
only this compact result is tracked.

## Post-reset checks

| Check | Result |
|---|---|
| `tt-smi -s` | pass |
| `tt-smi -ls` | pass |
| `PhysicalDiscovery.PrintHostTopology` | pass |
| `Cluster.ReportSystemHealth` | pass |
| `Cluster.ReportIntermeshLinks` | pass |
| `Cluster.TestMeshFullConnectivity` | skipped by stock runtime (`N300_2x2` does not support this test) |
| minimal `ttnn.open_mesh_device(mesh_shape=(1,4))` | fail before model code |

The minimal logical mesh failure is now a topology-mapping error rather than
the earlier heartbeat assertion:

```text
Graph specified in MGD could not fit in the discovered physical topology.
Mapping validation failed: 1 target node(s) are not mapped to any global node: 0.
```

Thus reset restored the low-level health probes, but did not make the current
stock mesh-graph/runtime mapping usable for a 1x4 logical mesh. This remains an
infrastructure/runtime topology blocker, not evidence against any placement
candidate. No model study was launched after the reset.

## Next operator/runtime action

Inspect the selected mesh-graph descriptor and physical-to-logical mapping for
the installed N300 system, then rerun the minimal mesh-open test. Do not retry
the 27-way model matrix until that test succeeds. No mapper eligibility,
numerical threshold, or cost-model rule should be changed in response to this
failure.
