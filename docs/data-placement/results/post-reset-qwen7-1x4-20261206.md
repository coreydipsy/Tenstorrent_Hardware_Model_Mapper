# Post-reset Qwen2.5-7B 1x4 capability admission (2026-12-06)

After the authorized board reset and successful count-2 descriptor bring-up,
the capability harness ran serially on `/home/corey/models/Qwen2.5-7B` with
`N300x1x4`, shape-driven candidates, and the unchanged strict thresholds.
The probe and all baseline token-trajectory recordings passed.

Summary from the complete admission artifact:

| Outcome | Count | Meaning |
|---|---:|---|
| Execution and placement passed, strict numerical pass | 10 | Eligible for the existing strict profile path |
| Execution and placement passed, numerical discrepancy | 7 | Eager/trace and requested layout worked; DRAM-relative gate failed |
| Geometry/program rejection | 2 | `w4`/`w8` attention contraction blocks do not divide the local input shard |

The ten strict passes were the DRAM baseline, ordinary residual/attention/MLP
L1 combinations, `r_auto__a_dram__m_dram`, and
`r_dram__a_l1_qkv_dram__m_dram`. Every one matched its requested placement and
passed eager/trace replay.

The seven execution-pass discrepancies were the mixed shape-driven attention
and MLP roles plus the BF16 QKV variant. Their worst observed DRAM-relative
metrics were:

| Candidate family | Minimum PCC | Maximum NRMSE |
|---|---:|---:|
| Shape-driven mixed roles with auto attention/MLP | 0.9065--0.9341 | 0.3597--0.4340 |
| `r_dram__a_l1_bf16__m_dram` | 0.2124 | 1.5571 |

These are retained as execution passes with numerical discrepancies, not
hardware or placement failures. DRAM remains a comparator rather than a
ground-truth claim; independent-reference/NLL work is still required before
any quality policy changes.

The two rejected candidates were `r_dram__a_wo_w4__m_dram` and
`r_dram__a_wo_w8__m_dram`, both rejected before execution because the selected
attention contraction block does not divide the local input shard in tiles.
This is a geometry/program constraint, not a fabric issue.

Raw per-layer evidence remains in the ignored generated study directory:
`experiments/placement_throughput/generated/post-reset-qwen7-1x4-20261206/`.
