# Qwen2.5-1.5B 1x4 joint smoke

## Matched hardware run

The run used the Qwen2.5-1.5B checkpoint with batch 1, traced decode,
`max_seq_len=1024`, host sampling, and a 16-token smoke workload. It used
`MESH_DEVICE=AUTO` with no manual placement override and the 1x4 mesh.

The joint selector chose:

```text
mesh=(1,4), DP=1
attention=Placement(intermediate_axis=None, model_axis=1)
mlp=Placement(intermediate_axis=1, model_axis=None)
local=DRAM analytical fallback
```

The complete plan was selected before model construction and pinned into the
decoder. The run passed (`1 passed, 43 deselected`) with a first-token rate of
58.96 tok/s and steady-state throughput of 56.06 tok/s. The full log is
preserved under
`experiments/placement_throughput/results/qwen15-1x4-joint-auto-20261207-v4/`.

This establishes unrestricted AUTO plan selection and exact execution for the
1x4 Qwen path. It is a capability smoke, not a ranking measurement: one short
run is insufficient for selection regret or cost-model validation.
