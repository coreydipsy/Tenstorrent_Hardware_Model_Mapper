# Synthetic activation-residency hardware results

Passed **16 component cases** and **24 fixed-input decode trace replays** on one Wormhole chip. This is a component correctness check, not a full-model or performance result.

## Tested configuration

- Source commit: `5fb753033f` on `data-placement`; no production code or cost-model edits were needed for these runs.
- Host: Boromir, two N300 boards; tests opened only logical device 0 as a `1x1` mesh, without fabric.
- Runtime Python: `/home/abhi/miniforge3/envs/metalium/bin/python` (Python 3.11); PyTorch `2.11.0+cpu`.
- Installed TTNN: `/home/abhi/tt-metal/ttnn/ttnn/__init__.py`; runtime root `/home/abhi/tt-metal`.
- Runtime checkout HEAD: `c9f91351c8136c20cc652d2763ddee45759fcf15`. This identifies the checkout, not necessarily the compiled library revision.
- Installed `_ttnn.so` SHA-256: `5342c4a4e608982ae201db6ad0f5002106d3af32f9dc52b7903f27327373bb8b`.
- BF16 weights and activations; MLP matmuls use HiFi4. Production RMSNorm retains its existing HiFi2 config.
- Synthetic weights use seed `20261028`; inputs use seed `1234 + rows`. Decode uses 32 tile-padded rows; prefill uses 128 rows.
- Pipeline: production auto-shard RMSNorm → production reference/optimized MLP → residual add, manually assembled by the harness.
- Existing `memory_first` objective with the unique legal single-chip placement. No selector calibration or cost code changed.
- Shared hardware experiment lock and idle-device checks before each process. No device resets.

## Results

Each row below includes both DRAM and L1 settings. Decode output configs were inspected on real operator result tensors, including norm, matmul, multiplication and residual addition. Weights remained in DRAM. Prefill remained in DRAM under either setting.

| Width / MLP width | Implementation | Phase | Cases passed | Minimum CPU-reference PCC | Max DRAM/L1 absolute difference | Trace replays |
|---|---|---|---:|---:|---:|---:|
| 256 / 1024 | reference | decode | 2 | 0.999960840 | 0.015625 | 6 |
| 256 / 1024 | reference | prefill | 2 | 0.999954939 | 0.000000 | 0 |
| 256 / 1024 | optimized | decode | 2 | 0.999960840 | 0.015625 | 6 |
| 256 / 1024 | optimized | prefill | 2 | 0.999954939 | 0.000000 | 0 |
| 2048 / 8192 | reference | decode | 2 | 0.999947071 | 0.000000 | 6 |
| 2048 / 8192 | reference | prefill | 2 | 0.999965906 | 0.000000 | 0 |
| 2048 / 8192 | optimized | decode | 2 | 0.999947071 | 0.000000 | 6 |
| 2048 / 8192 | optimized | prefill | 2 | 0.999965906 | 0.000000 | 0 |

Checks require finite values, CPU-reference Pearson correlation ≥ 0.99, DRAM/L1 closeness with `rtol=0.03, atol=0.02`, and exact agreement between trace replay and eager output for the same input. These are component-test thresholds, not a model-quality acceptance standard.

Canonical results: [small-width JSON](results-small-memoryfirst.json), [2048-width JSON](results-width2048.json). Local raw logs are under `generated/` and are Git-ignored. The JSON records every observed operator output memory configuration.

## Initial failure and runtime warnings

The device-open/add probe passed. The initial analytical MLP attempt then failed before executing an MLP: the existing selector called `get_fabric_routing_plane_channels` on a no-fabric single-chip mesh and raised `IndexError: map::at`. Its records remain in `generated/small.json` and `generated/small.log`. The successful runs use the existing memory-first objective; analytical/no-fabric initialization is not validated.

The runtime also emitted topology-discovery/fallback, shared-memory telemetry permission and row-major tile warnings. These did not prevent successful kernels or device close. Peak-memory telemetry is not used as evidence.

## Reproduce

From the repository root on this configured host, with idle devices:

```bash
env PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
  TT_METAL_HOME=/home/abhi/tt-metal TT_METAL_RUNTIME_ROOT=/home/abhi/tt-metal \
  TT_METAL_CACHE=/home/corey/.cache/tt-metal-residency ARCH_NAME=wormhole_b0 \
  PYTHONPATH=/home/corey/tt-metal-mapper HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  timeout --signal=TERM --kill-after=10s 300s \
  /home/abhi/miniforge3/envs/metalium/bin/python \
  experiments/activation_residency/synthetic_hardware.py \
  --dim 2048 --hidden 8192 \
  --output experiments/activation_residency/generated/new-run.json
```

Use `--dim 256 --hidden 1024` for the smaller case. Capture stdout/stderr to a new log. Select a new output path to preserve earlier evidence. Paths and device mapping need adjustment on another host.

## Independent verification and remaining scope

Agent `verify_completed_residency` inspected the script, canonical JSON and logs without rerunning hardware. It confirmed 16 successful cases, actual requested residency, the reported numerical differences, 24 exact fixed-input trace replays, and the initial analytical failure.

Not covered: full decoder/model integration, attention/QKV/KV cache, Gemma, distributed normalization, multi-chip collectives/fabric, changing-input trace replay, BF8 precision, infeasible-L1 failure handling or capacity stress. No latency/throughput speedup is established. Follow-up [attention and production decoder-block validation](DECODER_RESULTS.md) now covers part of this remaining scope. The exclusions above describe this earlier component suite.
