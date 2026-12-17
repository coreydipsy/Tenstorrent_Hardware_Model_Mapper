# Qwen2.5-7B local placement validation, 28 November 2026

The fresh 1×4 Wormhole study strictly admitted DRAM and L1 attention with the
projection in DRAM. Direct-L1 QKV was rejected at the unchanged PCC/NRMSE
gate, as recorded in the separate admission report. Development measurements
fit a frozen two-candidate latency profile; held-out measurements were never
used to refit it. The study resumed its prescribed fifth repetition after a
recoverable Ethernet heartbeat failure interrupted validation.

| Prompt | DRAM TPOT | L1 TPOT | Auto TPOT | Auto choice | Median regret | Status |
| ---: | ---: | ---: | ---: | --- | ---: | --- |
| 256 | 24.515 ms | 24.638 ms | 24.831 ms | DRAM | 1.29% | Accepted close; range inconclusive |
| 768 | 24.517 ms | 24.683 ms | 24.583 ms | DRAM | 0.27% | Clear pass |
| 1536 | 24.943 ms | 24.805 ms | 24.817 ms | L1 attention, QKV in DRAM | 0.05% | Accepted close; range inconclusive |

The validated profile passed the existing ≤3% median-regret admission policy.
The ordinary-generation smoke at 256 tokens selected and executed DRAM,
measuring 24.204 ms TPOT. This validates the 1×4 local selection path for the
two admitted candidates; it does not admit direct-L1 QKV on Qwen7B.

The Qwen2.5-1.5B 1×4 paired repeat remained a non-calibration diagnostic.
Automatic versus manual direct-L1 median difference was **−1.02%** across eight
balanced pairs, compared with +3.95% in the earlier eight-pair run. Individual
new pair differences ranged from −6.01% to +5.96%. This does not establish a
stable automatic-path penalty. The provisional profile was not promoted by
this diagnostic.

Qwen2.5-7B was then probed on a separate 2×2 four-chip topology. The probe
passed, but its first 128-token DRAM trajectory failed while constructing the
fabric reduce-scatter route: `Could not find any forwarding direction from
src (M0, D2) to dst (M0, D1)`. This reproduces the prior Qwen1.5B 2×2
baseline blocker. No 2×2 L1 candidate or latency calibration ran.

Compact archives excluding weights, converted caches, and correctness tensors:

| Archive | SHA-256 |
| --- | --- |
| [Qwen7B 1×4 validated study](qwen7-1x4-validated-20261128.tar.gz) | `e791d3f22992533982c5fac995cd71f60f9803570a32b86fb66b85f62680e39a` |
| [Qwen1.5B paired repeat](qwen15-1x4-paired-repeat-20261128.tar.gz) | `b1203efb04d041f01e983826f4e3165412a2d05a306bd845ea6cc78522395681` |
| [Qwen7B 2×2 baseline failure](qwen7-2x2-baseline-failure-20261128.tar.gz) | `d5fa638eb06451debf0962eb6a8e9858e3b404856d622ad0e1858afc42785a6` |

A separate 1×4 admission study is checking width-sharded attention and MLP
placement candidates on Qwen7B. Its results are not part of this profile.
