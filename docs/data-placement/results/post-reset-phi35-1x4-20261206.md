# Post-reset Phi-3.5-mini 1x4 capability admission (2026-12-06)

Phi-3.5-mini was evaluated on the recovered four-device 1x4 mesh with the
count-2 Boromir descriptor. The capability-study gates and numerical
thresholds were unchanged.

| Outcome | Count | Meaning |
|---|---:|---|
| Strict execution/placement/eager-trace pass | 11 | Eligible under the existing strict path |
| Execution/placement pass with numerical discrepancy | 7 | Retained for independent-reference quality analysis |
| Execution or layout failure | 1 | Width-8 attention program rejected before execution |

The 18 execution passes all reported the requested memory placement and
completed both eager and trace runs. The all-DRAM baseline, ordinary DRAM/L1
residency combinations, residual-auto, attention-auto, and width-4 attention
program passed execution. The rejected candidate was
`r_dram__a_wo_w8__m_dram`; its exact error was
`AttentionLayoutError: Attention contraction block must divide each input
shard in tiles`. This is a kernel geometry/program restriction, not a
hardware or placement failure.

Seven shape-driven/alternate attention candidates executed successfully but
did not meet the unchanged DRAM-relative strict numerical gate. Across their
prompt lengths, minimum PCC ranged from 0.9650 to 0.9952 and maximum NRMSE
from 0.0983 to 0.2649. They remain execution passes requiring independent
higher-precision and model-quality validation; DRAM is recorded only as a
comparator, not as ground truth.

The raw per-run admission record is retained in the ignored generated study
directory:
`experiments/placement_throughput/generated/post-reset-phi35-1x4-20261206/`.
No numerical threshold was relaxed and no candidate was silently excluded.
