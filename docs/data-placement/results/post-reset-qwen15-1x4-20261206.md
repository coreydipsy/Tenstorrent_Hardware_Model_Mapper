# Post-reset Qwen2.5-1.5B 1x4 admission (2026-12-06)

After the authorized board reset, the existing block-placement harness was
run serially on `/home/corey/models/Qwen2.5-1.5B` using `N300x1x4` and the
count-2 Boromir descriptor. The probe passed and topology opened four devices.

The eight ordinary DRAM/L1 residency combinations all passed execution,
requested placement observation, eager/trace replay, and the unchanged strict
numerical gate. The shape-driven residual candidate
`r_auto__a_dram__m_dram` also passed those gates and selected a width-sharded
L1 residual layout. The complete raw admission artifact is retained locally
at `experiments/placement_throughput/generated/post-reset-qwen15-1x4-20261206-v2/`
(the large generated JSON is intentionally not committed).

Three shape-driven attention/MLP role combinations were rejected by the
unchanged strict numerical gate at the first checked tensor, with measured
values:

| Candidate family | PCC | NRMSE |
|---|---:|---:|
| `r_dram__a_dram__m_auto`, `r_auto__a_dram__m_auto`, `r_dram__a_auto__m_dram`, `r_auto__a_auto__m_dram` | 0.998823--0.998953 | 0.045817--0.048699 |
| `r_dram__a_auto__m_auto`, `r_auto__a_auto__m_auto` | 0.998967 | 0.045817 |

These are numerical-admission discrepancies, not fabric or allocator
failures; the strict thresholds remain unchanged. A future capability-study
run should record these execution passes separately from strict eligibility,
then compare them with an independent reference before any quality policy is
changed.
