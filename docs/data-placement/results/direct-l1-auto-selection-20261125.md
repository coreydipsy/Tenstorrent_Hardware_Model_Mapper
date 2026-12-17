# Direct-L1 QKV automatic selection: 2026-11-25

The automatic block registry now has a separate `r_dram__a_l1_qkv_l1__m_dram`
candidate. It uses interleaved L1 for the decode QKV input and output, while
keeping residual and MLP activations in DRAM. The existing
`r_dram__a_l1__m_dram` candidate keeps QKV in DRAM. Direct-L1 candidates enter
calibration only with `--include-direct-l1`, and a runtime selector can use one
only from an exact, strictly admitted, held-out-validated profile. The strict
PCC >= 0.999, NRMSE <= 0.05, and exact trace gates were not changed.

## Qwen2.5-1.5B, one Wormhole chip

The focused study measured DRAM, L1 attention with QKV in DRAM, and direct-L1
QKV. All three passed eager and trace admission at 128- and 2048-token prompt
contexts. Direct-L1 matched the DRAM reference exactly on all 255 checked
snapshots in each eager and trace run (minimum PCC 1.0, maximum NRMSE 0.0).
Development used four prompt lengths and three repetitions per candidate.
Coefficients were frozen before held-out measurement; all held-out runs and the
ordinary-generation smoke passed.

| Held-out prompt tokens | DRAM TPOT (ms) | L1, QKV in DRAM (ms) | Direct-L1 QKV (ms) | Frozen-profile choice | Validation |
| ---: | ---: | ---: | ---: | --- | --- |
| 256 | 17.0758 | 17.0348 | 18.2011 | L1, QKV in DRAM | clear pass; 0.82% measured regret |
| 768 | 17.3084 | 17.3702 | 18.5217 | L1, QKV in DRAM | clear pass; 0.89% measured regret |
| 1536 | 17.4926 | 17.6449 | 18.6154 | DRAM | accepted close; 0.91% measured regret, inconclusive range |

Times are median end-to-end decode TPOT, excluding iteration zero, with host
sampling and the reference backend. The 1536-token row has five repetitions
after the study's noise-resolution runs; the others have three. Direct-L1 was
about 6.4–7.0% slower than DRAM in these held-out contexts, so the automatic
selector correctly kept it eligible but did not select it. The 768-token
choice differs from the measured DRAM winner by a near tie; the reported
regret and uncertainty are retained in `validation.json`.

The validated profile is [qwen15-1x1-profile-validated.json](qwen15-1x1-profile-validated.json).
It is bound to this exact checkpoint, runtime, host, device, program/source
identity, and execution configuration. The compact
[one-chip archive](direct-l1-qwen15-1x1-20261125.tar.gz) contains the manifest,
probe, admission, trajectories, per-run JSON, frozen fit, validation, and
smoke evidence. It excludes converted weights and tensor snapshots.

## Qwen2.5-1.5B, 1×4 mesh

The separate analytical-objective 1×4 study passed DRAM baseline trajectories
and strict eager/trace admission for all three candidates at both contexts.
Direct-L1 matched its DRAM reference exactly in the checked 1×4 snapshots.
The original run stopped after 32 development timing measurements at an ETH
heartbeat failure in topology discovery. The
[partial 1×4 archive](direct-l1-qwen15-1x4-partial-20261125.tar.gz) preserves
that first stopping point.

On November 26, the remaining development runs passed and a provisional
profile was frozen. Held-out validation completed with bounded retries of
topology-discovery heartbeat failures. Each failed worker's state and log was
archived before retry; 75 timing and 13 automatic-selection runs eventually
passed. The installed UMD checks heartbeat advancement with a compiled 50 ms
timeout, so the study's 1800-second subprocess timeout could not address this
error. The retry supervisor did not change the runtime, source identity,
timing window, coefficients, or quality/performance gates.

| Held-out prompt tokens | Predicted choice | Measured best | Median regret | Gate result |
| ---: | --- | --- | ---: | --- |
| 256 | Direct-L1 QKV | L1, QKV in DRAM | 0.33% | Accepted close; range inconclusive |
| 768 | Direct-L1 QKV | DRAM | 6.86% | Failed; range inconclusive |
| 1536 | DRAM | DRAM | 0.65% | Clear pass |

The 768-token miss prevented promotion. No validated 1×4 profile or smoke result
exists. Repeated heartbeat errors also warrant separate device-health review.
The [completed validation archive](direct-l1-qwen15-1x4-validation-20261126.tar.gz)
retains the provisional fit, held-out report, run metadata, and archived failure
evidence without converted weights or tensor snapshots. Joint 1×4/2×2 ranking
and cross-model generalization remain unvalidated.
