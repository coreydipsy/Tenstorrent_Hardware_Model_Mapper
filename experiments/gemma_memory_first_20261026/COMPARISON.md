# Memory-first versus Auto-Shard

Three repetitions per selector/case. Ratio > 1 means memory-first is slower. Timed-phase proxy = batch × TTFT + (decode steps − 1) × TPOT; excludes compilation and the first decode step.

| Model | Case | Heuristic ok/resolved | Auto-Shard ok/resolved | Heuristic / Auto time | Heuristic chips | Auto chips |
|---|---|---:|---:|---:|---|---|
| gemma | short | 0/3 | 3/3 | pending | [] | [4] |
| gemma | short_long_output | 0/3 | 3/3 | pending | [] | [4] |
| gemma | medium | 0/3 | 3/3 | pending | [] | [4] |
| gemma | long | 0/3 | 0/3 | pending | [] | [] |
| gemma | very_long | 0/3 | 0/3 | pending | [] | [] |
| gemma | long_short_output | 0/3 | 0/3 | pending | [] | [] |
| gemma | batch4 | 0/3 | 3/3 | pending | [] | [4] |

Resolved includes explicit deferrals after a matching configuration exhausted retries; deferrals are not timings. See generated/coverage_gaps.json.
