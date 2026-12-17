# Gemma 3 27B 27-way capability study: fabric block

Two fresh probe attempts were made before model construction:

- `N150x4`, which the runner maps to a 2x2 mesh;
- `N300x1x4`, which the runner maps to the paper's 1x4 mesh.

Both probes passed the host physical-discovery preflight but failed while the
stock Metalium runtime opened the mesh:

`connected_eth_cores.size() >= edge.connected_chip_ids.size()`
(`Expected 6 eth links from physical chip 1 to physical chip 2`).

No checkpoint tensors, kernels, or placement candidates were constructed, so
this is an infrastructure/topology block rather than evidence against any of
the 27 placement combinations. The exact failed state, manifest, preflight,
and runtime log are preserved under:

- `block_hardware_results/gemma3-1x4-27way-20261207/` (`N150x4`/2x2 alias)
- `block_hardware_results/gemma3-1x4-27way-20261207-v2/` (`N300x1x4`/1x4)
- `block_hardware_results/gemma3-1x4-27way-20261207-v3/` (fresh 1x4 retry
  after a passing standalone preflight)

The standalone physical-discovery preflight passed again for v3, but opening
the four-device mesh still failed with the same stock control-plane error.
Therefore the fabric is not healthy for distributed mesh creation even though
the lightweight discovery probe succeeds. The cells should be retried only
after the control-plane/link topology issue is repaired.
