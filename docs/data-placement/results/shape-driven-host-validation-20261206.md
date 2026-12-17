# Shape-driven host validation (2026-12-06)

The shape-driven placement and joint-selection changes pass the focused host
regression suite without requiring an accelerator:

```text
97 passed, 77 subtests passed
```

The suite covers:

- complete-plan ranking and DRAM fallback when no local profile is present;
- all seven non-baseline DRAM/L1 role combinations;
- structural reachability for the five paper-model families and 1x1, 1x4,
  and 2x2 mesh identities;
- explicit quality opt-in for both direct-L1-QKV candidates;
- residual grids derived from padded local shape and capacity;
- MLP and attention grid, block, subblock, and live-tensor-envelope planning;
- runtime scope, profile identity, manual overrides, and pinned-plan freezing.

This is a source-level regression result, not hardware admission. The current
hardware follow-up is paused at an `e1-6` Ethernet heartbeat failure before
model construction, so no numerical or eager/trace conclusion is inferred from
that failure.

The planners retain every geometry/capacity-valid candidate tuple and use the
largest feasible tuple only as the deterministic runtime fallback. Ranking
alternatives remain available to the joint cost model; this host suite does not
promote a latency profile or change numerical thresholds.
