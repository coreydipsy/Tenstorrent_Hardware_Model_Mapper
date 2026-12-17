# Direct-L1 paired 768-token diagnostic (27 November 2026)

Qwen2.5-1.5B ran on the four-chip 1×4 Wormhole mesh with the same checkpoint,
768-token prompt, forced token trajectory, host sampling, and 127 timed decode
steps per run. Eight balanced repetitions compared DRAM, interleaved L1 with
QKV in DRAM, direct-L1 QKV, and automatic selection from the frozen provisional
profile. This is a diagnostic, not a new calibration or held-out validation.

| Comparison | Median paired difference |
| --- | ---: |
| Automatic versus manual direct L1 | +3.95% |
| Automatic versus DRAM | +2.09% |
| Manual direct L1 versus DRAM | -0.36% |

Automatic selection chose direct L1 in every pair. Its policy, observed local
layouts, attention/MLP weight placements, device/runtime identity, token
positions, feature size, and timing window matched manual direct L1. Automatic
was slower than manual direct L1 in seven of eight pairs. Absolute automatic
TPOT ranged from 17.039 to 18.848 ms; manual direct L1 ranged from 16.929 to
17.403 ms. DRAM also had an occasional slow run (up to 18.890 ms), so device
or host variability contributes, but it does not fully explain away the
repeated automatic/manual gap.
In six pairs, at least 81 of 127 individual automatic steps were slower than
the matching manual steps; the largest pair had a 1.19 ms median step gap.
Thus, a few long-tail iterations alone do not explain the result.

The automatic path needs further execution/timing diagnosis before fresh
latency fitting. No numerical threshold or 3% promotion gate was changed, and
the provisional 1×4 profile remains unvalidated. The archive
[`direct-l1-qwen15-1x4-paired-20261127.tar.gz`](direct-l1-qwen15-1x4-paired-20261127.tar.gz)
contains the manifest, frozen provisional profile, prompt and trajectory,
diagnostic report, and all run specs/results/states. It excludes weights and
converted tensor caches. Archive SHA-256:
`efa8ea1b832a951635abc0a812dd4d93419f2fc14c8ae308dfd471d1b9d01850`.
