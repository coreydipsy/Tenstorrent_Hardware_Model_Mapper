# Direct interleaved L1 QKV program diagnostic (2026-11-25)

Hardware: Wormhole device 0, installed Metalium runtime at
`/home/abhi/tt-metal`, Qwen2.5-1.5B checkpoint at
`/home/corey/models/Qwen2.5-1.5B`. The tests reused the frozen 128-token
prompt and token trajectory from `block-hw-01f9-attempt4/qwen15-interleaved`.
Each worker used the shared hardware lock. These runs are untimed and do not
change calibration or automatic candidate admission.

The first-block diagnostic compared the original DRAM QKV, a matched explicit
2D multicast program in DRAM, original direct L1 QKV, and the same explicit
program with L1 input/output. The explicit DRAM control matched the original
DRAM baseline at every captured stage. Original direct L1 first failed the
strict threshold at paged SDPA (PCC 0.93496078; NRMSE 0.35663915). With the
matched explicit program, raw QKV and all downstream captured attention stages
matched DRAM exactly. The diagnostic recorded interleaved L1 for both QKV
input and output. It does not establish that the compiled kernels are identical;
it establishes that this explicit program choice removes the observed
first-block difference.

The manual direct-L1 path now pins that tested program. On a fresh full-decoder
run, Qwen2.5-1.5B passed the existing strict eager gate for all 255 captured
comparisons over 28 layers and 128 recorded decode tokens. All 255 snapshots
matched the fresh DRAM eager baseline exactly. The run recorded 10,752 layout
observations, including L1 attention activations; the DRAM MLP and residual
policies were unchanged.

The initial trace run failed for both DRAM and direct L1 at `hidden/191/0`
(PCC 0.30357492; NRMSE 1.13997501), while their trace snapshot files matched
each other exactly. Investigation found a harness error: its per-layer copies
were made during the pre-capture compile run, then never updated by trace
replay. The logits and KV-cache snapshots had already matched. A first attempt
to move the copies into capture failed because their clone program had not
been warmed before trace capture; Metalium rejected a write during capture.
That failed worker was terminated, the shared lock was released, and no device
reset was attempted. The harness now warms each clone during the compile run,
discards those old copies before capture, and retains the copies made inside
the captured trace.

A fresh source-identified run then passed **DRAM eager, DRAM trace, direct-L1
eager, and direct-L1 trace** over the same 128 recorded decode tokens. The
direct-L1 eager snapshots matched DRAM eager at all 255 checked keys (PCC 1,
NRMSE 0); its trace snapshots matched its eager snapshots exactly at all 255
keys. The strict numerical and exact-trace gates were unchanged. This is a
single-model, single-chip result, not automatic-selection admission or proof
that every attention temporary resides in L1.

Raw artifacts (including logs, full snapshot tensors, and exact source identity):
`experiments/placement_throughput/generated/attention-qkv-matched-program-20261125-01/`
and
`experiments/placement_throughput/generated/attention-direct-l1-admission-20261125-03/`.
The earlier trace failure and aborted trace-copy attempt remain in `-01/` and
`-02/` respectively.
