# S selector hardware probe checkpoint — 2026-12-08

## Purpose

Check whether the existing single-chip runtime is usable for the pending
Qwen2.5-1.5B selected-grid validation, and whether the installed stock local-L1
read microbenchmark can provide the missing L1 service-rate datapoint. No
decoder candidate was timed and no analytical parameter was changed.

## Device/runtime state

- Acquired `/tmp/tt-metal-hardware-experiments.lock` nonblocking. `fuser`
  reported no open users for `/dev/tenstorrent/0` or `/dev/tenstorrent/1`.
- `tt-smi -s` enumerated four N300 ASIC telemetry records, each with a
  nonzero heartbeat, `FAULTS=0`, and `ETH_LIVE_STATUS=0x3c3cc3c3`. This is not
  sufficient to establish usable multi-chip routing.
- The stock `PhysicalDiscovery.PrintHostTopology` test passed with
  `TT_MESH_GRAPH_DESC_PATH` set to the installed
  `n150_mesh_graph_descriptor.textproto`.
- The repository's synthetic Python runtime probe opened a 1×1 mesh using
  physical device 0, ran a small add, and closed the device successfully.
  Machine-readable result: `s-selector-single-chip-runtime-probe-20261208-v2.json`.

## Local-L1 microbenchmark outcome

The installed stock executable is
`/home/abhi/tt-metal/build/test/tt_metal/perf_microbenchmark/old/noc/test_noc_read_local_l1`.
Its source reads each worker's own L1 buffer through a data-movement NOC
kernel. The intended command used an 8×8 worker grid, 256 BF16 tiles per core
(512 KiB/core), and validation enabled.

No throughput number was produced:

1. With the default mesh descriptor, the executable failed during its
   one-device control-plane mapping.
2. With the N150 descriptor, stock topology discovery passed, but the
   executable could not write generated mapping files inside the shared
   `/home/abhi/tt-metal` tree.
3. Setting a temporary writable `TT_METAL_RUNTIME_ROOT` avoided that
   permissions error, but the executable then reported that physical chip 0
   was not present in the generated control-plane mapping.

Raw logs are retained beside this report as
`local-l1-service-microbenchmark-20261208*.log`. The shared runtime was not
modified, no reset was performed, and the failure is a standalone benchmark
setup/control-plane issue rather than a failure of S execution.

## Interpretation and next step

The existing selector's L1 rate remains the documented 32 GB/s/core
architecture ceiling proxy. The failed benchmark was not used to replace or
fit that value. A 1×1 Python smoke is successful, so the exact Qwen residual
6×8 candidate could still be evaluated through the supported decoder runner
once its normal source-identity and health-preflight gates pass. Until that
candidate is measured, Qwen's global selected-plan regret remains unknown;
its 0% result applies only to the existing measured subset. MLP and attention
S ranking claims remain excluded because the sampled configurations fail the
unchanged strict numerical gate.
