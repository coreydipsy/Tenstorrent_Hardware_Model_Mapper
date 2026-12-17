# Attention placement cost-model integration

The block selector now has an opt-in experimental candidate for the validated width-sharded attention path:

`r_dram__a_l1w2__m_dram` and `r_dram__a_l1w2__m_l1`

These candidates use L1 attention activations, a `2x1` local core grid, QKV in DRAM, and the existing safe projection settings. They are represented in a profile only when it declares `experimental_candidates: true` and supplies measured latency coefficients. The selector ranks them with the same predicted TPOT model as DRAM and interleaved L1 candidates.

Set `AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY=1` to permit these candidates. Without that setting, the strict selector ignores them even if a profile contains coefficients. This gate is separate from numerical correctness checks; no existing gate is weakened. Model, mesh, runtime, program, and hardware-admission identity checks remain mandatory.

The existing profiles remain backward compatible and continue selecting only their declared candidates. A future calibration run should add the two width-sharded candidates and their measured coefficients to a fresh profile before enabling automatic selection.
