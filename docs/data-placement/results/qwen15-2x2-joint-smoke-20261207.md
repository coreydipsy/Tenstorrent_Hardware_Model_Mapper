# Qwen2.5-1.5B 2x2 joint smoke

## Result

The unrestricted joint selector reached device construction on the four-chip
`N150x4` 2x2 mesh. It selected:

```text
mesh=(2,2), DP=1
attention=Placement(intermediate_axis=0, model_axis=None)
mlp=Placement(intermediate_axis=0, model_axis=None)
local=DRAM analytical fallback
```

Topology discovery, mesh opening, weight loading, and prefill through 1024
tokens completed. The run stopped during JIT compilation before decode because
`reader_unary_interleaved_ln_rm_gb.cpp` declared an unused `beta_args`
accessor under a gamma-only configuration and the installed command uses
`-Werror`:

```text
warning: variable 'beta_args' set but not used [-Wunused-but-set-variable]
```

This is a general kernel warning/build issue, not a placement, capacity,
fabric-routing, or numerical failure. The full log is preserved under
`experiments/placement_throughput/results/qwen15-2x2-joint-auto-20261207-v1/`.
The smallest fix is to mark the optional accessor `[[maybe_unused]]`; a retry
is required to establish 2x2 execution after that source change.
