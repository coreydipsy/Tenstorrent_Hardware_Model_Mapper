# Qwen2.5-1.5B attention L1 numerical fix

Hardware: Wormhole device 0, single chip. Runtime/checkpoint/trajectory were held equal to the frozen `block-hw-01f9-attempt4/qwen15-interleaved` study. Gates remained PCC >= 0.999 and NRMSE <= 0.05 on logical batch-1 tensors.

## Findings

- Plain L1 QKV projection failed first at paged SDPA: PCC 0.93496078, NRMSE 0.35663915.
- BF16 L1 QKV was rejected: paged SDPA PCC 0.96620351, NRMSE 0.25767428.
- Allocating only the QKV output in DRAM was rejected and reproduced the original failure.
- Staging both the QKV input and output through the baseline DRAM/BF8 path, followed by the required BF16 L1 head staging, passed every captured attention stage exactly (PCC 1.0, NRMSE 0.0).

Inactive padded batch rows can contain nonfinite values in `nlp_concat_heads_decode`; the comparator now selects only the active batch row for padded activation stages and still checks full head tensors.

This is a first-decode, first-attention-block numerical admission result. Full decoder trajectory and throughput validation remain separate gates before cost-model calibration or automatic selection.
