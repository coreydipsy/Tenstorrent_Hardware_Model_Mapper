# Shape-driven local core-grid selection

The residual path now exposes `legal_residual_core_grids` and
`select_residual_core_grid` in `auto_shard/local_layout.py`. They operate on
the measured padded local device shape, enumerate every rectangular grid within
the physical worker grid, require tile-aligned shards, and optionally reject a
grid when the estimated simultaneous live-tensor bytes plus workspace exceed
the supplied unreserved-L1 capacity.

`residual_core_grid="auto"` selects the largest remaining legal grid at
construction time. This ordering is a deterministic capacity choice, not a
latency ranking; the cost model remains responsible for performance ranking.
Existing explicit `(2, 1)`, `(4, 1)`, and `(8, 1)` policies are unchanged.

The candidate generator accepts an optional padded local shape and capacity and
adds all newly legal two-dimensional width-sharded grids while retaining the
legacy entries. Callers without shape information therefore preserve the old
candidate registry, while model construction can use the derived set once
cross-chip sharding has established the local shape.

TTNN remains authoritative for actual allocation and kernels. The host helper
only filters geometry and a conservative live-tensor envelope; it does not
claim that the estimate replaces TTNN allocator or circular-buffer checks.
MLP and attention already use the same shape-driven enumeration pattern and
now expose deterministic `select_mlp_plan` and `select_attention_plan`
helpers. These select the largest legal core count, then the lowest estimated
live-tensor peak, while retaining every enumerated plan for later hardware
measurement and cost-model ranking. Their additional contraction, block,
subblock, grouped-head, and workspace constraints remain enforced by the
existing planners.

At runtime, setting `mlp_core_grid="auto"` or
`attention_core_grid="auto"` performs this selection only after TTNN has
created the cross-chip-local tensors. The selected plan is stored on the
module and reused for every projection in that invocation, so QKV/Wo and
gate/down/up projections cannot independently choose incompatible grids.
Explicit grids and the default interleaved/DRAM paths do not enter this
selector. This keeps feasibility separate from ranking: the full plan tuples
remain available to the candidate/cost-model layer, while the initial runtime
fallback uses the deterministic largest-feasible-grid heuristic.

Host tests cover both auto runtime paths. Hardware validation currently covers
the residual auto policy on Llama 3.1-8B and Llama 3.2-1B 1x1, all five paper
models on 1x4, and Qwen2.5-1.5B, Llama 3.1-8B, Llama 3.2-1B,
Phi-3.5-mini, and Qwen2.5-7B on 2x2. Complete mixed policies have passed
eager and trace execution in each listed cell; Gemma's 1x1/2x2 cells remain
capacity-constrained in the baseline matrix.

The profile-free joint selector can include these candidates with the explicit
`AUTO_SHARD_INCLUDE_SHAPE_DRIVEN=1` opt-in. When the joint optimizer is
explicitly enabled with `AUTO_SHARD_JOINT_SELECTION=1`, this capability is
enabled as part of that joint opt-in and does not require a second flag. It resolves `auto` grids from
pre-device local geometry and the conservative L1 envelope, then adds the
analytical local correction to the existing TP/DP cost. The default selector
and manual overrides remain unchanged, and DRAM remains the fallback when the
shape-driven candidate is infeasible.

The structural candidate set contains the all-DRAM fallback plus all seven
non-baseline combinations of residual, attention, and MLP residency. Each L1
role uses an independently shape-driven width-sharded grid, so the optimizer
can reject or rank roles independently instead of exposing only one all-L1
policy. QKV-in-L1 remains an additional quality-opt-in candidate because it
uses a distinct projection kernel.

The forced joint-plan smoke
([observation](results/joint-shape-driven-qwen15-1x4-20261205.json)) selected
`r_auto__a_auto__m_auto` on Qwen2.5-1.5B 1x4 and executed all 28 layers. The
observer confirmed the selected attention and MLP weight placements, residual/
attention/MLP L1 policies, QKV DRAM staging, and stable eager/trace execution.
An unforced smoke on the same cell ranked an existing interleaved policy first;
that is expected from the provisional analytical estimate and does not remove
the shape-driven candidate from the joint search.
