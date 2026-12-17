# Qwen2.5-1.5B 1x2 baseline: fabric block

A minimal stock `ttnn.open_mesh_device(mesh_shape=(1,2))` succeeded with the
count-6 N300 descriptor, so the topology is representable by the mapper.
However, the first ordinary batch-1 traced Qwen2.5-1.5B decode failed during
Metalium topology discovery before model construction:

```text
Timed out waiting for ETH heartbeat on core e1-6
ETH core heartbeat check failed ... post code: 2040000
```

The run is preserved under
`experiments/placement_throughput/results/qwen15-1x2-baseline-20261207T192040Z/`.
This is an intermittent fabric-health failure, not evidence that 1x2 is
infeasible or that any placement candidate is unsupported. The 1x2 27-way
study remains unstarted until the ordinary DRAM baseline completes.
