# Multi-chip Ethernet heartbeat investigation (2026-12-06)

## Scope and safety

No device reset, reboot, firmware flash, or process belonging to another user
was performed. Model studies were stopped while the fabric gate is unhealthy.
Only read-only inventory and bounded stock diagnostics were run under the
shared hardware lock.

## Reproduction independent of Auto-Shard

The smallest useful topology probe is the stock TT-Metal physical-discovery
test:

```bash
flock -w 30 /tmp/tt-metal-mapper-hw.lock timeout 30s \
  /home/abhi/tt-metal/build_Release/test/tt_metal/tt_fabric/test_physical_discovery \
  --gtest_filter=PhysicalDiscovery.PrintHostTopology --gtest_color=no
```

It fails before a logical mesh or model is created, in
`TopologyDiscovery::create_ethernet_map()` with:

```text
Timed out waiting for ETH heartbeat on core e1-0/e1-6 (NOC0)
ETH core heartbeat check failed ... post code: 2040000
```

The stock health binary shows the same result:

```bash
flock -w 30 /tmp/tt-metal-mapper-hw.lock timeout 30s \
  /home/abhi/tt-metal/build_Release/test/tt_metal/tt_fabric/test_system_health \
  --gtest_filter=Cluster.ReportSystemHealth --gtest_color=no
```

`Cluster.ReportIntermeshLinks`, `Cluster.TestMeshFullConnectivity`, and
`ttnn.get_num_devices()` independently fail at the same topology-discovery
boundary. No Auto-Shard, decoder, allocation, or kernel code runs.

## Hardware and software observations

* The host exposes two N300 PCIe functions (`01:00.0`, `03:00.0`), both bound
  to the `tenstorrent` driver, and two device nodes (`/dev/tenstorrent/0,1`).
* Sysfs reports matching card and firmware metadata on both cards: ARC
  `2.37.0.0`, Ethernet `7.5.0`, firmware bundle `19.5.0.0`, M3 app
  `5.12.0.0`, M3 bootloader `129.2.0.0`, TT-Flash `0.3.6.5`.
* The stock runtime is `/home/abhi/tt-metal` at commit
  `38cbce4d3b7f3808940100bf47e7360c35adcfda`; the same runtime emits the
  heartbeat failure. This rules out a mapper-only issue. The logs establish
  no firmware-version mismatch, but firmware/UMD health remains the owning
  layer because the failure is inside UMD topology discovery.
* `tt-smi --version` returns `4.0.0`, but bounded `tt-smi -ls` and `tt-smi -s`
  produce no telemetry before timeout while reading board/SMBus information.
  This is an additional board-management warning, not a placement result.
* The failing ASIC ID is consistently `9957416965`. The logical failed core
  alternates between e1-0 and e1-6 across attempts, indicating an unstable
  link/fabric state rather than a deterministic tensor or mesh-plan failure.
  The current diagnostics cannot map that remote ASIC ID to a PCIe card because
  topology discovery fails before the physical map is emitted.

Tenstorrent's runtime CI issue tracker describes the same failure class—tests
dying in `TopologyDiscovery::create_ethernet_map()` with an ETH heartbeat
failure—and attributes it to UMD/firmware or an unhealthy runner rather than
the test body. See [tt-metal issue #43579](https://github.com/tenstorrent/tt-metal/issues/43579).

## Recommended operator recovery

1. Drain the hardware queue and confirm no `/dev/tenstorrent/*` users remain.
2. Run the two bounded probes above and inspect `tt-smi`/telemetry for
   Ethernet heartbeat, link-up, CRC/FEC, retrain, ARC heartbeat, PCIe-link,
   and firmware-bundle metrics. These are the relevant metrics exposed by
   Tenstorrent telemetry.
3. If the owner approves, perform the machine's documented warm device reset
   using the installed `tt-smi`/board procedure, then rerun the probes. Do not
   resume model studies until `ReportSystemHealth` and
   `PrintHostTopology` both pass.
4. If reset does not restore heartbeats, escalate to the machine owner for a
   full board power-cycle or firmware recovery and confirm that both N300
   cards carry the same compatible firmware bundle/runtime build.

No recovery action was performed in this investigation. Multi-chip model
experiments remain blocked; host-side tests and non-device development can
continue safely.

## Runner preflight and owner hand-off

The study runner now performs the stock topology probe before `probe`, `admit`,
`collect`, `validate`, or `smoke`. It writes `fabric-preflight.json` and refuses
to start a model if the probe fails:

```bash
python experiments/placement_throughput/block_placement.py probe \
  --directory <study-dir> --checkpoint <checkpoint> \
  --runtime-root /home/abhi/tt-metal
```

The escape hatch `--skip-fabric-preflight` is reserved for host-only debugging;
it must not be used to launch a hardware study while the fabric is unhealthy.

Recovery requires explicit machine-owner approval and the ability to drain the
shared queue, inspect device telemetry, and perform the site's documented warm
reset (normally root or the platform's device-admin role). The operator should
record the reset time and affected card IDs, then rerun both stock probes under
the shared lock. If either still fails, only the machine owner should authorize
a board power-cycle or firmware recovery; researchers should not run those
commands themselves. Resume experiments only after both probes pass twice, with
matching firmware metadata on both N300 cards.

## Approved recovery outcome (2026-12-06)

The machine owner approved a warm reset. Before it, no process had an open
`/dev/tenstorrent` node and `/tmp/tt-metal-mapper-hw.lock` was free. The exact
command was:

```bash
flock -w 30 /tmp/tt-metal-mapper-hw.lock timeout 180s \
  /usr/local/bin/tt-smi --reset 0 1
```

It returned exit code 0. Immediately afterward, `tt-smi -ls` listed both N300
cards (`010001451182209e` and `0100014511822005`), telemetry returned matching
firmware and nonzero heartbeats, `PhysicalDiscovery.PrintHostTopology` passed,
and `Cluster.ReportSystemHealth` passed with links up and zero uncorrected
codewords/retrains. `Cluster.ReportIntermeshLinks` also passed (the N300
system reports that it does not expose intermesh links). The stock full-mesh
test was skipped because `N300_2x2` does not support that specific test.

The first Gemma launch after reset hit another transient UMD heartbeat during
device discovery, before allocation. The independent stock probes passed
again afterward. A second attempt with the same paper baseline completed all
62 layers and 200 traced decode steps:

* mesh 2x2, batch 1, maximum sequence length 1024;
* attention weights `(intermediate_axis=0, model_axis=1)`;
* MLP weights `(intermediate_axis=1, model_axis=0)`;
* all-DRAM local placement;
* average decode iteration `107.71 ms` (`9.28 tok/s`);
* pytest result: `1 passed`.

Thus the earlier Gemma 2x2 OOM was not reproduced under the matched paper
configuration. The transient heartbeat remains an infrastructure concern, so
the saved health logs should be checked before each later multi-chip study.
No reboot, power-cycle, or firmware action was needed.

## Runtime configuration override investigation (2026-12-07)

The installed stock runtime does not expose a supported Python or environment
variable that can repair this control-plane failure. `ttnn.open_mesh_device`
accepts a mesh shape and physical device IDs, but no `FabricConfig` or routing
mode. In Metalium, `FabricConfigDescriptor` is supplied when constructing the
internal `MetalEnv`; the available `FABRIC_1D`/`FABRIC_2D` values are C++ API
controls, not mapper-level environment settings. A custom mesh-graph descriptor
can be selected through runtime options, but it cannot create missing physical
Ethernet links and is therefore not a safe workaround for the reported
`Expected 6 eth links` assertion. No source or runtime setting was changed as
part of this investigation.

The correct next action remains operator-level link/firmware recovery followed
by the two stock probes. The mapper must not silently switch topology modes or
classify the blocked placement cells as software failures.

Evidence is retained under
`experiments/placement_throughput/results/fabric-recovery-20261206T084518Z/`.

The focused follow-up L1 target (`r_l1__a_dram__m_l1`) was not present in the
eligible joint-plan set for this exact Gemma 2x2 paper weight pair, so the
runner stopped before opening hardware. This is an existing profile/eligibility
boundary, not a placement execution failure or a new numerical result; no
threshold or allowlist was changed.

After the scope and validator fixes, the same Gemma paper configuration also
executed with the selected `r_l1__a_dram__m_l1` policy. All 62 layers and 200
traced decode steps passed, with observed activation placement
`residual=l1, attention=dram, mlp=l1`; average decode time was `103.48 ms`
(`9.66 tok/s`). The target was pinned for validation after ranking (its
analytical rank was 33), so this run demonstrates executable selection and
placement, not a performance claim.

The all-L1 candidate `r_l1__a_l1__m_l1` also completed the same 2x2 paper
workload: 62 layers, 200 traced decode steps, and `1 passed`. Its observed
residency was `residual=l1, attention=l1, mlp=l1`; the attention implementation
continued to use its existing DRAM-staged-QKV kernel path. Average decode time
was `103.86 ms` (`9.63 tok/s`). This confirms the local placement capability
is executable for the full L1 combination without claiming that QKV itself
avoids DRAM.
