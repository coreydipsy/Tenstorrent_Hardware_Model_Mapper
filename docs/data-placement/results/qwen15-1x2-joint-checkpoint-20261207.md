# Qwen2.5-1.5B 1x2 joint-selection checkpoint

## Evidence

The stock two-device path was tested with the paper-style batch-1 traced
decode. A DRAM-only run completed successfully after disabling the joint and
shape-driven selectors (`AUTO_SHARD_JOINT_SELECTION=0` and
`AUTO_SHARD_INCLUDE_SHAPE_DRIVEN=0`). Its output is preserved under
`experiments/placement_throughput/results/qwen15-1x2-dram-baseline-20261207-v2/`.

The first joint AUTO run reached model planning and selected:

```text
mesh=(1,2), DP=1
attention=Placement(intermediate_axis=1, model_axis=None)
mlp=Placement(intermediate_axis=1, model_axis=None)
local=r_l1__a_dram__m_l1
```

It then stopped before device execution with
`Analytical local candidate lacks numerical admission for this model/weight
pair`. This was a software boundary in `local_analytical.validate_pinned`,
not a placement or hardware failure: the selected local tuple was valid but
the weight pair had no historical profile.

## Fix and validation

Joint/profile-free validation now admits all ordinary DRAM/L1 interleaved and
shape-driven tuples structurally, while retaining the direct-L1-QKV quality
opt-in and capacity/geometry rejection checks. The focused host suite passed
89 tests after this change. The source change is not a numerical-threshold
relaxation and does not add a model-specific allowlist.

## Remaining work

Two bounded retries were attempted after the fix. The first correctly
rejected a manually pinned `MESH_DEVICE=N150x4` invocation because joint AUTO
selection requires `MESH_DEVICE=AUTO`. The second used `MESH_DEVICE=AUTO` and
the required 1x2 force, but stopped during firmware compilation in a temporary
writable runtime overlay. The JIT command mixed mapper sources under
`/home/corey/tt-metal-mapper` with `TT_METAL_RUNTIME_ROOT=/tmp/corey-tt-runtime`,
whose `ttnn` and `tt_metal` trees point at `/home/abhi/tt-metal`; compilation
then failed while resolving `ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp` from
`tilize.cpp`. The log also contains the `-ftt-nttp` flag, but the actionable
failure is the source/include-tree mismatch. This is a runtime/toolchain
identity problem, not a mapper or placement result. The original shared
runtime also cannot write its generated fabric mapping as `corey`, so future
retries need one source-matched runtime root plus a separate writable cache and
output directory. Do not infer timing or selection quality from this
checkpoint.
