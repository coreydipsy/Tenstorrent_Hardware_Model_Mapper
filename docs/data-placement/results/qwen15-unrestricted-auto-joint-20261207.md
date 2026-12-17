# Qwen2.5-1.5B unrestricted AUTO joint smoke

The final pipeline smoke removed `FORCE_MESH` and ran with
`MESH_DEVICE=AUTO`, joint selection enabled, and shape-driven candidates
enabled. The selector chose:

```text
mesh=(1,1), DP=1
attention=Placement(intermediate_axis=None, model_axis=None)
mlp=Placement(intermediate_axis=None, model_axis=None)
local=DRAM analytical
```

The runtime opened the four-chip mesh, selected a 1x1 submesh exactly as
planned, captured trace, and completed the same batch-1 / max-seq-1024 /
16-token smoke at 55.34 tok/s (`rc=0`). The log is preserved at
`experiments/placement_throughput/results/qwen15-unrestricted-auto-joint-20261207-v1/run.log`.

This is a plan-freezing and execution-consistency result, not a performance
ranking claim. The analytical selector is allowed to choose DRAM and a
smaller mesh when that is its predicted optimum.
