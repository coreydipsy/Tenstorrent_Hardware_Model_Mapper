# Plan: selectable core-sharded residual layouts

## Scope

Expose supported local layouts incrementally. The first executable boundary is
**decode residual storage and residual additions**, alongside existing independent
DRAM/L1 interleaved attention/MLP controls. Support `interleaved` (default) and
L1 `width_sharded`, `height_sharded`, or `block_sharded` residuals with an explicit
rectangular core grid anchored at (0, 0). This is local core placement, independent
of tensor distribution across chips. No KV, weight or cost-model change.

Attention projections, MLP matmuls, distributed norms and collectives keep their
existing supported interleaved contracts. Explicit conversions surround them;
we do not imply every kernel supports arbitrary sharded inputs/outputs. Residual
additions actually consume/produce the selected core-sharded tensors.

## Interface

Extend the frozen activation policy with `residual_layout="interleaved"` and
`residual_core_grid=None` (Python `(x, y)` tuple). Environment controls are
`AUTO_SHARD_RESIDUAL_LAYOUT` and `AUTO_SHARD_RESIDUAL_CORE_GRID=4x1`.
Existing explicit policies override all environment inputs as before. A sharded
choice requires residual memory `l1` and an explicit positive grid; interleaved
rejects a grid. Unknown layouts and malformed grids fail during host preparation.
Effective-layout logging includes layout/grid; old interleaved policies preserve
existing behavior. CPU tests cover precedence and immutability.

## Geometry and execution

Derive shard geometry from each tensor's *padded local per-device* shape, not its
global multi-chip shape. Flatten leading dimensions into matrix height. Require
tile-aligned dimensions and exact divisibility: width divides by number of cores
for width sharding, height divides by core count for height sharding; block
sharding divides height by grid Y and width by grid X. Each shard dimension must
be a multiple of 32. Reject unsupported geometry rather than padding a logical
residual or silently choosing a different layout. Check grid against device
compute/storage bounds. Row-major orientation defines deterministic mapping.

A shared helper computes memory configs and converts without freeing aliases.
At block entry convert to the selected residual layout. Before norms, convert a
borrowed residual view back to its role's interleaved memory; keep the residual
operand sharded for the later join. Before each addition convert the module
output to the residual's exact layout and request that same output config. After
each addition preserve the selected local layout unless an existing mesh
collective requires interleaved input. Mesh partitions/gathers must receive
interleaved tensors, followed by reapplication of local layout at the next join.
Final model handoff continues to normalize to DRAM interleaved.

Implement all standard replicated/fused/stack-fractured paths and Gemma's
separate optional-norm ordering. Existing prefill paths remain unchanged.
Inspect TTNN shape metadata carefully for multi-chip shards; if accurate local
geometry cannot be determined, reject the combination explicitly.

## Validation and completion

1. CPU tests: invalid settings, grid/tile geometry, exact shard mapping, no-op
   conversions, default compatibility, prefills unchanged, standard/Gemma branch
   coverage and both operands/output config at joins. Existing residency suite
   must continue passing.
2. Single-chip hardware: actual sharded residual adds and interleaved norm/module
   staging, real reference/optimized production decoder, synthetic weights,
   independent CPU math, KV correctness and changing-input trace replay. Width
   sharding over a 4x1 core grid is the principal decode test (padded height32).
   Test height/block configurations separately on shapes with enough rows;
   reject layouts whose geometry does not fit the decode shape.
3. Compare each backend with matched interleaved L1 outputs, include a long decode
   across a KV page boundary, record actual shard specs and runtime/source IDs.
   No performance claim, no silent fallback, no resets.
4. Read-only verification agent approves plan before implementation and reviews
   final source/results. Hardware claims remain limited to actual tested shapes.

A future milestone can expose MLP/attention local layouts with per-operation
program configs. This milestone provides actual configurable core-sharded
residual execution rather than only allocating and immediately discarding a
sharded copy.

## Completion

Plan review approved before implementation; source review approved afterward.
Implemented in Python using existing kernels. CPU suite: 35 passing tests.
Main hardware matrix: 216 decoder eager/trace steps plus 18 component eager/trace
steps, with exact interleaved-baseline matches. One separate four-step probe
passed; a component topology-setup failure and corrected attempt are preserved.
See [hardware evidence](../../experiments/activation_residency/LOCAL_LAYOUT_RESULTS.md).

Final agent review approved source and sampled evidence with no blockers. Complete
matrix/hash/metric checks were also performed programmatically by the primary agent.
