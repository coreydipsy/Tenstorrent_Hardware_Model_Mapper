# Qwen2.5-1.5B multi-chip joint-search smokes

All six runs used the same checkpoint, batch-1 traced decode, maximum sequence
length 1024, host sampling, and a 16-token smoke workload. The joint runs
used unrestricted AUTO planning with a forced mesh; the explicit runs held
the cross-chip path fixed and forced L1-interleaved residual, attention, and
MLP activations.

| mesh | joint AUTO local / tok/s | explicit L1 local / tok/s | outcome |
| --- | ---: | ---: | --- |
| 1x2 | DRAM / 60.21 | L1 interleaved / 59.42 | both pass |
| 1x4 | DRAM / 58.96 | L1 interleaved / 58.45 | both pass |
| 2x2 | DRAM / 50.47 | L1 interleaved / 55.33 | both pass |

The joint selector froze the complete mesh, TP/DP, attention/MLP weight
placements, and local choice before device construction. Fabric initialized on
all four chips for every 1x4 and 2x2 run, and all tests passed eager setup and
trace replay. The full machine-readable record is
`qwen15-multichip-joint-smokes-20261207.json`.

These are capability smokes, not ranking studies: each row is one short
repetition and cannot establish selection regret. The DRAM choice is a valid
outcome of the current analytical model; the explicit L1 passes show that L1
remains executable rather than being silently excluded.
