# Attempted `get_num_links` fix for Ring topology on degenerate meshes

File: `ttnn/cpp/ttnn/operations/ccl/common/host/moe_utils.cpp`
Function: `get_num_links(...)`

## Problem
On a 1x2 Ring (`FABRIC_1D_RING`), `get_num_links` returned 0 → clamped to 1, so the
collective only set up a single eth link instead of all 6.

Two independent causes, both rooted in Ring topology using `BoundaryMode::WRAP`:

1. **Phantom size-1 axis.** WRAP on a size-1 mesh axis maps a coord onto *itself*
   (`((0+1)%1+1)%1 == 0`), so `get_neighbor` reports a valid neighbor for the N/S
   direction even though no physical N/S links exist →
   `get_num_available_routing_planes_in_direction` returns 0 → drags the `min` to 0.

2. **2-chip ring forward==backward.** On axis 1 (size 2) WRAP marks both E and W
   applicable, and the W-neighbor is a genuinely different chip (D1), so a
   `*neighbor != coord` guard does NOT filter it. But forward and backward share one
   physical edge, recorded under a single direction (E for D0); the other direction
   (W) reports 0 planes → drags the `min` to 0.

## NOTE
These edits fixed 1x2 Ring but **broke 1x4 Ring** (reason TBD) — reverted for now.
Likely the `planes_in_direction > 0` skip changes which directions constrain the min
on a real (>=3 node) ring where the wrap link is a distinct physical edge.

## Edit 1 — `applicable_to_coord` lambda (was: `size_t /*axis_size*/`, body `return neighbor.has_value();`)

```cpp
    auto applicable_to_coord = [&](const MeshCoordinate& coord,
                                   size_t cluster_axis,
                                   size_t axis_size,
                                   tt::tt_fabric::RoutingDirection direction) -> bool {
        // A size-1 axis carries no traffic, so it has no real links to scan. In Ring topology the
        // WRAP boundary mode would otherwise map such an axis onto the coordinate itself and report
        // a phantom neighbor with 0 routing planes, dragging the mesh-wide min (and thus num_links)
        // down to 1. Only count directions that reach a genuinely different chip.
        if (axis_size <= 1) {
            return false;
        }
        auto boundary_mode = detail::get_boundary_mode(topology);
        int offset = positive_direction(direction) ? 1 : -1;
        auto neighbor = coord.get_neighbor(mesh_shape, offset, cluster_axis, boundary_mode);
        return neighbor.has_value() && *neighbor != coord;
    };
```

## Edit 2 — guard the `min` so a 0-plane direction can't set the bottleneck

```cpp
                    // A direction with 0 routing planes is not a usable link, so it must not set the
                    // mesh-wide bottleneck. On a 2-chip Ring the WRAP boundary marks both E and W as
                    // applicable, but forward and backward share one physical edge that is recorded
                    // under a single direction -- the other reports 0 and would otherwise collapse the
                    // min to 0 (clamped to 1). Skipping it lets the real direction's plane count win.
                    if (planes_in_direction > 0) {
                        num_available_routing_planes = std::min(num_available_routing_planes, planes_in_direction);
                    }
```

## Edit 3 — sentinel guard (attempted, not applied) before the mmio-subtraction block

```cpp
    // If no applicable direction had any routing planes, the sentinel was never overwritten; fall
    // back to a single link rather than letting SIZE_MAX flow into the arithmetic below.
    if (num_available_routing_planes == std::numeric_limits<size_t>::max()) {
        num_available_routing_planes = 1;
    }
```
