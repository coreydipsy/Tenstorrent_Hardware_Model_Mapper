# Default joint Auto-Shard smoke, 30 November 2026

Automatic mesh selection now uses the complete mesh, TP/DP, weight-placement,
and local activation ranking by default. `AUTO_SHARD_JOINT_SELECTION=0` restores
the previous mesh-first path; explicit manual residency and independent local
cost-model selectors keep their existing precedence. No numerical admission
threshold changed.

A four-chip Qwen2.5-1.5B smoke ran with `MESH_DEVICE=AUTO`, `FORCE_MESH=1x4`,
batch 1, host sampling, trace, a 128-token prompt and 128 decode iterations.
`AUTO_SHARD_JOINT_SELECTION` and `AUTO_SHARD_JOINT_PROFILES` were both unset.
The selected complete plan used mesh 1×4, DP 1, attention weights `(None, 1)`,
MLP weights `(1, None)`, and `r_l1__a_l1__m_l1` without a latency profile.
Observed attention and MLP placements and L1 policies matched on all 28 layers;
the demo passed. This verifies the default selection and execution path, not
the latency estimator's prediction error.

The host cost-model and preparation suite passed (102 tests), including default,
explicit opt-out, manual override, independent selector, and joint-plan
propagation cases.

Compact [smoke archive](joint-default-smoke-20261130.tar.gz) contains the
observed plan/layout JSON and demo log, excluding weights and tensor caches.
SHA-256: `0e57d0b24bd5c6a0eacd80ea824bd45f7363fd0649c44f094dd9c5d7e3735433`.
