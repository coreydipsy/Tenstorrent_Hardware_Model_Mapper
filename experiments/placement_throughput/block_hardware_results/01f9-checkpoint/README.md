# Shared decoder placement: hardware checkpoint

Measured from `01f9aff260` plus the study-worker fixes in `metadata/fixes.patch`.
The publication commit contains that measured source version. Historical MLP
calibrations are unchanged. See [the full results report](../../BLOCK_PLACEMENT_HARDWARE_RESULTS.md)
and [the attention capability plan](../../../../docs/data-placement/attention-core-layout-plan.md).

| Study | Status | Artifact |
| --- | --- | --- |
| Qwen2.5-7B, eight interleaved policies | Validation and smoke passed | `qwen7b-interleaved-results.tar.gz` |
| Qwen2.5-1.5B, eight interleaved policies | Validation and smoke passed | `qwen15-interleaved-results.tar.gz` |
| Qwen2.5-7B, expanded residual/MLP layouts | 13 admitted; 156 development runs; frozen fit; first held-out comparison only | `qwen7b-expanded-results.tar.gz` |
| Qwen2.5-1.5B, expanded layouts | Not started; deferred by user priority | No fabricated result/profile |

The user requested a meaningful checkpoint followed by attention capability work.
The expanded fit is **not validated or promoted**. Its remaining held-out runs
and smoke are unfinished. An extra completed 768-token baseline sample is retained;
one worker was allowed to finish while parking its controller and that run's
unfinalized state is unused. This intentional park is not a device failure.

Archives preserve study-relative manifests, prompts, recorded trajectories, run
specs/states/results/logs, admission, freeze and profiles where actually present.
They exclude `tensor-cache/`, pretrained weights and `correctness/` tensor snapshots.
The latter remain on the TT machine under:

`/home/corey/tt-metal-mapper/experiments/placement_throughput/generated/block-hw-01f9-attempt4/<study>/correctness/`

`setup-attempts-results.tar.gz` preserves the original setup failures and restart
history, excluding the same large directories. `metadata/` preserves commands,
source fixes, known user interruptions and the intentional parking decision.
The serial driver is historical orchestration, not an instruction to restart
large benchmarks automatically.

The JSON summaries contain per-context raw repetitions, medians and all rejected
plans/reasons. Independent audits verified timing averages, history features,
choices, regret, frozen hashes and **109 retained snapshot hashes** on the machine.
105 CPU tests passed. The expanded audit says `validation_complete=false`.

## Inspect and verify

Use the measured publication source version and Python 3.11 or newer. Extract the
three study archives into this directory (each archive has its own study prefix).
Then recompute the independent arithmetic audit without needing TTNN or weights:

```bash
sha256sum -c SHA256SUMS
python audit_results.py --checkpoint --allow-missing-snapshots \
  qwen7b-interleaved qwen15-interleaved qwen7b-expanded
```

The flag explicitly records excluded snapshots as missing instead of claiming
that their bytes were locally verified. On the TT machine, run the audit from
the original study root without that flag to verify actual snapshot hashes.
Audits write fresh `*-independent-audit.json` files; use a separate extracted copy
if preserving the checked-in publication hashes.

`profiles/` exposes copies of both validated interleaved profiles and the clearly
named expanded provisional profile. The production loader accepts only the validated
files, subject to their exact host/device/checkpoint/runtime/source/history domain.
Opening a different physical chip can make selection skip; the recorded study
worker explicitly pins chip 0. Do not broaden the domains, overwrite coefficients,
or relabel the expanded file as validated.

Changes to attention execution require new numerical evidence and future fresh
calibration. To resume the parked study unchanged, first check out this measured
source version and retain the original frozen inputs. Its held-out measurements
must never become fit data while still being called fresh validation.
