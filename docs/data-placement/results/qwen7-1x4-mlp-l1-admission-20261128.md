# Qwen2.5-7B interleaved MLP-L1 admission on 1×4

The four-chip Wormhole study used the installed Qwen2.5-7B checkpoint, batch 1,
host sampling, matched recorded trajectories, and the same 128-token decode
window at 128- and 2048-token prompts. The existing strict numerical gates
and exact eager/trace checks were unchanged.

| Attention activation | MLP activation | Admission |
| --- | --- | --- |
| DRAM | DRAM | Passed baseline |
| DRAM | L1 interleaved | Passed |
| L1 interleaved, QKV projection in DRAM | DRAM | Passed |
| L1 interleaved, QKV projection in DRAM | L1 interleaved | Passed |

Each candidate passed eager and trace checks at both prompt lengths. This
establishes Qwen7B execution capability for the two additional MLP-L1
placements on the fixed 1×4 mesh.

The compact [admission archive](qwen7-1x4-mlp-l1-admission-20261128.tar.gz)
contains the manifest, probe, trajectories, admission decision, and run
specs/results. It excludes weights, converted caches, and correctness tensor
dumps. SHA-256:
`a1b5daf590e29e12ae0857efe14e87a24f51cd1782f3d32ea66e84cc91429510`.

## Frozen latency validation, 29 November 2026

The study completed matched development collection, froze its coefficients,
then passed held-out validation under the existing ≤3% measured-regret policy.
The table gives median TPOT from three or five independent held-out runs per
candidate, in milliseconds. `A=L1` uses the safer QKV-in-DRAM attention path.

| Prompt | A=DRAM, M=DRAM | A=DRAM, M=L1 | A=L1, M=DRAM | A=L1, M=L1 | Auto choice | Auto TPOT | Regret |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 256 | 24.300 | 24.482 | 24.416 | **24.015** | A=L1, M=L1 | 24.650 | 2.65% |
| 768 | 25.171 | **24.142** | 24.604 | 24.798 | A=L1, M=L1 | 24.434 | 1.21% |
| 1536 | 24.876 | 24.667 | 24.768 | **24.437** | A=DRAM, M=L1 | 24.792 | 1.46% |

At 768 and 1536 tokens the selected layout was not the measured fastest, but
its median regret remained within the frozen 3% policy. The 256- and
1536-token ranges were marked inconclusive and accepted as close; the
768-token comparison was a clear pass. The ordinary-generation 256-token smoke
selected and executed A=L1, M=L1 and measured 24.069 ms TPOT. These numbers
support the validated fixed-mesh local selector; they do not establish a
TP-versus-DP or 2×2 topology comparison.

The compact [validated study archive](qwen7-1x4-mlp-l1-validated-20261129.tar.gz)
contains the frozen profile, held-out report, smoke decision, and run specs and
result summaries. It excludes weights, converted caches, and correctness
tensors. SHA-256:
`0eb1305c642efbe3d071e5856d01af23a213a36f4d1318ba34c10d333d697bec`.
