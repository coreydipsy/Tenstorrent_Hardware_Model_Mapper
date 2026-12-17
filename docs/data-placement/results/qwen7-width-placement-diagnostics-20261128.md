# Qwen2.5-7B width-sharded attention on 1×4

This is a capability and numerical diagnostic, not a calibrated latency
profile. All runs used the same Qwen2.5-7B checkpoint, four-chip 1×4 mesh,
host sampling, forced trajectories, and 128-token decode window.

The registered experimental width-sharded candidates with MLP in DRAM or L1
were both rejected before execution: Qwen7's estimated live attention tensor
envelope was **268,544 bytes/core**, above their **262,144-byte** policy budget.
The study's DRAM and safer interleaved-L1 controls passed admission.

A separate manual diagnostic used a **320 KiB** attention tensor budget. Its
268,544-byte envelope plus the existing 1 MiB workspace reserve is below the
recorded 1,465,568-byte unreserved L1 capacity. This checks a budgeted local
layout, without changing the registered candidate or any numerical threshold.

| Prompt | Manual width execution | Strict DRAM numerical gate | Eager/trace replay | Worst PCC vs DRAM | Worst NRMSE vs DRAM |
| ---: | --- | --- | --- | ---: | ---: |
| 128 | Passed | Failed | All 675 checks exact | 0.9341 | 0.3597 |
| 2048 | Passed | Failed | All 675 checks exact | 0.9690 | 0.2493 |

The strict failure remains recorded. A separate, explicitly opted-in
quality-tolerant diagnostic allowed the same manual layout to complete and
record every numerical difference. Exact eager/trace replay establishes
repeatable execution of this layout; it does not establish acceptable model
quality. No Qwen7 width-sharded candidate was admitted for automatic selection,
and no width-sharded latency calibration or profile promotion was performed.

The study harness was corrected so its automatic and smoke runs propagate the
experimental opt-in when such candidates are eventually eligible. It also
finishes an interrupted prescribed five-repetition noise check before scoring.
These fixes were host-tested; this Qwen7 diagnostic does not validate a new
automatic width-sharded profile.

The compact [result archive](qwen7-width-placement-diagnostics-20261128.tar.gz)
includes plans, manifests, admission decisions, run specs/results, and
trajectories. It excludes weights, converted caches, and correctness tensor
dumps. SHA-256:
`41309f0d0ccc863e4b77c4be418932e08b0ee938f6bdd2d4518acb976976ca1a`.
