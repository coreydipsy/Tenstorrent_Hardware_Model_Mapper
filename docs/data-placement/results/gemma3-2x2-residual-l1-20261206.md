# Gemma 3 27B 2x2 residual-L1 validation (2026-12-06)

Using the matched paper weight placement `(attention 0,1; MLP 1,0)`, batch 1,
maximum sequence length 1024, tracing, and 200 decode steps, the joint
selector selected `r_l1__a_dram__m_dram`.

All 62 layers and 200 decode steps passed with observed residency
`residual=l1, attention=dram, mlp=dram`. Average decode time was `106.83 ms`
(`9.36 tok/s`). This is one execution-coverage run; no numerical thresholds
or performance coefficients were changed.
