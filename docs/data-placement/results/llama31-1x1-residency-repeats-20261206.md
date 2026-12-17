# Llama 3.1 8B 1x1 repeated residency timing study

This study measured the seven candidates currently admitted for the exact
Llama 3.1 8B 1x1 identity.  The 1x1 weight placement is represented by
`(intermediate_axis=None, model_axis=None)` for both attention and MLP; using
2D axes on a 1x1 mesh is an invalid target and was recorded as a pre-device
setup failure.  Each admitted candidate was run three times with batch size 1,
maximum sequence length 1024, a 128-token prompt, 200 traced decode steps,
and identical timing boundaries.

All 21 admitted-candidate invocations passed execution and trace replay.
The strict-admission matrix does not currently include
`r_dram__a_dram__m_l1` for this exact Llama 3.1 1x1 identity; that candidate
was not silently treated as a placement failure and remains available for
separate numerical/reference investigation.

| Candidate | Median decode (ms) | Regret vs measured winner |
|---|---:|---:|
| `r_l1__a_l1__m_l1` | 41.57 | 0.00% |
| `r_l1__a_dram__m_l1` | 41.75 | 0.43% |
| `r_l1__a_l1__m_dram` | 42.14 | 1.37% |
| `r_dram__a_l1__m_l1` | 42.26 | 1.66% |
| `r_l1__a_dram__m_dram` | 42.30 | 1.76% |
| `r_dram__a_l1__m_dram` | 43.06 | 3.58% |
| `r_dram__a_dram__m_dram` | 42.66 | 2.62% |

The profile-free analytical selector ranked
`r_l1__a_dram__m_l1` first for the paper-independent 1x1 candidate set.  Its
measured regret against the fastest eligible candidate was 0.43%, within the
five-percent target.  The measured winner was all-L1, so this is evidence that
the selector is close enough for this cell, not a claim that L1 is universally
faster.

The two earlier attempts are preserved separately: one used a trajectory JSON
where a prompt JSON was required, and one supplied 2D weight axes to a 1x1
selector.  Both stopped before device open and add no hardware result.

The machine-readable archive is
`experiments/placement_throughput/results/llama31-1x1-residency-repeats-20261206-v4`.
