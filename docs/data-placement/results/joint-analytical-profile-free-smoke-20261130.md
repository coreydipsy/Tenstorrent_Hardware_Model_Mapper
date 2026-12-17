# Profile-free joint local selection, 30 November 2026

The opt-in joint selector now estimates local activation traffic as a
correction to the existing analytical compute and cross-chip model. Numerical
admission and hardware feasibility remain separate. A matching validated
latency profile may refine a measured candidate, but is not needed to include
the strictly admitted local layouts in the search. No production default or
strict numerical threshold changed.

On the installed four-chip Wormhole line, a Qwen2.5-1.5B hardware smoke used
`MESH_DEVICE=AUTO`, `FORCE_MESH=1x4`, the analytical objective, host sampling,
trace, a 128-token prompt and 128 decode iterations. No joint profile index
was set. The selector chose mesh 1×4, DP 1, attention weights `(None, 1)`, MLP
weights `(1, None)`, and `r_l1__a_l1__m_l1` with `profile: null`. The
instrumented decode observed the selected attention and MLP policies and
weight placements on all 28 layers. The ordinary demo passed. This is a
selection/execution smoke; it is not a latency-model accuracy or numerical
equivalence experiment. Earlier strict admission of this same execution
policy is the numerical capability evidence; the execution kernels and
thresholds were not changed here.

Host-side checks passed: 49 focused tests covering analytical candidate
enumeration, scope, geometry, measured-profile precedence, legacy joint
ranking, and model preparation. The analytical traffic estimate is deliberately
first order. Current profile-free local admission remains limited to tested
model/weight-pair combinations on 1×4, batch 1, DP 1, host sampling and trace.
The 2×2 DRAM fabric route remains blocked, and broader mesh/DP local execution
requires separate capability validation. Existing source-bound latency
profiles no longer match this changed execution-source snapshot.

Compact [smoke archive](joint-analytical-profile-free-smoke-20261130.tar.gz)
contains only the observed plan/layout JSON and demo log, excluding weights and
tensor caches. SHA-256:
`2c9564db7f0c1654e404cbf7eff42344f37880bea5ca98cb4bf940efb4699345`.
