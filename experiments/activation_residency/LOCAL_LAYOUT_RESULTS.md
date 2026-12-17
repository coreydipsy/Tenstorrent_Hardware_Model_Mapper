# Core-sharded residual layout validation

Passed six production decoder configurations, **216 eager steps and 216
changing-input trace replays**, plus six standalone addition configurations,
**18 eager steps and 18 trace replays**. This tests actual core-sharded residual
computation using existing TTNN kernels. No C++ kernel or cost model was changed.

## Production decoder matrix

Reference and optimized modules each ran 36 steps with:

| Residual layout | Core grid | Shard shape |
|---|---|---|
| L1 interleaved baseline | Runtime-managed banks | N/A |
| L1 width-sharded | 4x1, cores (0,0) through (3,0) | 32x512 |
| L1 block-sharded | 4x1, cores (0,0) through (3,0) | 32x512 |

Attention/MLP activations remain DRAM interleaved in this matrix. Each backend's
sharded outputs matched its own interleaved baseline exactly. Each trace replay
matched its eager output exactly. All trajectories crossed the KV page boundary
at position 32 and retained independent CPU output/KV-history checks.
Minimum output PCC: **0.996143401**; minimum KV PCC: **0.999903440**; required: 0.99.

There were 2,484 eager operation observations, recording actual memory configs
including shard shape, core ranges and orientation. Addition operands and output
must match the shape-aware sharded config. Norms/projections/products/module
boundaries must match their interleaved consumer policies. The existing
single-chip Llama-3.2-1B-shaped synthetic block, Meta/fused-QK rotary and performance
precision setup from [the preceding report](DEFAULT_PROFILE_RESULTS.md) is reused.

## Height and two-dimensional block coverage

The decoder's padded height is 32, so a multi-core height split would produce
sub-tile shards and is intentionally rejected. Separate component tests call the
same production residual-add helper on these valid padded shapes:

| Layout | Tensor matrix | Core grid | Per-core shard |
|---|---|---|---|
| Width | 32x2048 | 4x1 | 32x512 |
| Height | 128x2048 | 2x2 | 32x2048 |
| Block | 64x2048 | 2x2 | 32x1024 |

Each runs BF16/BF16 and BF16/BFP8 operands with BF16 output, three independently
changing input pairs per case. All sharded results match the corresponding
interleaved addition exactly; CPU PCC is at least **0.999997020**. All 18 trace
replays exactly match eager outputs. Actual output shard configs are asserted
and recorded, including the nontrivial height and 2D block splits.

## Attempts and provenance

[Machine-readable evidence](local-layout-results.json) records all main per-step
metrics and counted observations, source SHA256 values on base `09316fb96e`, exact
harness hashes and raw-report paths/hashes. Full JSON, logs and output tensors
remain under ignored `generated/`. The six decoder launch records are in
`generated/local-launches.json` (all exit 0).

An initial four-step reference width-sharded decoder probe also passed; its
results are recorded separately and excluded from the totals above. It preceded
formatting of the harness. The first standalone component attempt failed during
device topology mapping, before any tensor test. Its report is preserved. The
second used the same explicit mesh descriptor already selected by the decoder
imports and passed. No device resets or placement fallbacks were used.

Runtime: the same installed TTNN and single Wormhole chip as preceding reports.
For the standalone harness on this host, set:

```bash
export TT_MESH_GRAPH_DESC_PATH=/home/abhi/tt-metal/tt_metal/fabric/mesh_graph_descriptors/n300_2x2_mesh_graph_descriptor.textproto
python experiments/activation_residency/synthetic_local_layout.py \
  --output /tmp/local-layout-new-attempt.json
```

Use the configured Metalium Python/runtime/cache environment described by the
preceding reports. Both harnesses acquire the shared hardware lock and check
that devices are idle. Always use fresh output paths.

## Limits

The CPU suite passes 35 tests, including geometry rejection, local versus global
shapes, heterogeneous-device rejection, grid bounds, policy precedence, alias/dtype
preservation, all residual paths, Gemma branches, mixed memory and prefill.
Hardware evidence covers a single-chip standard decoder and standalone additions.
Multi-chip/Gemma/full-model execution, other dtypes, capacity and performance are
not established here. Attention/MLP core-sharded matmuls are a later extension.

The exact historical decoder harness is now preserved in [this snapshot](snapshots/synthetic_decoder_local_layout.py).
