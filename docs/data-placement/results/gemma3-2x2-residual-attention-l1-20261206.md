# Gemma 3 27B 2x2 residual+attention-L1 validation (2026-12-06)

Matched paper configuration: attention weights `(0,1)`, MLP weights `(1,0)`,
batch 1, maximum sequence length 1024, trace enabled, and 200 decode steps.

The joint selector selected `r_l1__a_l1__m_dram`. The run completed all 62
layers and 200 decode steps with observed residency
`residual=l1, attention=l1, mlp=dram`. The attention path retained the
existing DRAM-staged-QKV implementation. Result: `1 passed`, average decode
time `106.31 ms` (`9.41 tok/s`).

This is an execution-coverage result from one run, not a calibrated ranking or
numerical-equivalence claim.
