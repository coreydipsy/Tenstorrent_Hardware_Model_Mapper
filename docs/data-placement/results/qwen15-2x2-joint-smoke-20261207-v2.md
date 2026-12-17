# Qwen2.5-1.5B 2x2 joint smoke — passed

After marking the optional layernorm beta accessor `[[maybe_unused]]`, the
same bounded smoke passed on the four-chip `N150x4` 2x2 mesh. The unrestricted
joint selector chose:

```text
mesh=(2,2), DP=1
attention=Placement(intermediate_axis=0, model_axis=None)
mlp=Placement(intermediate_axis=0, model_axis=None)
local=DRAM analytical fallback
```

The complete plan was selected before model construction, the requested DRAM
activation residency was logged, traced decode completed 16 tokens, and the
test passed (`1 passed, 43 deselected`). First-token rate was 53.34 tok/s and
steady-state throughput was 53.01 tok/s. The full log is preserved under
`experiments/placement_throughput/results/qwen15-2x2-joint-auto-20261207-v2/`.

This establishes Qwen2.5-1.5B joint-plan execution on 1x4 and 2x2, but is a
capability smoke rather than a repeated ranking measurement.
