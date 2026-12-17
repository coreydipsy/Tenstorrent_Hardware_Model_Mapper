# Synthetic attention and decoder validation

Passed **10 single-chip configurations**, containing **104 eager decode steps** and **104 changing-input trace replays**. Production attention and decoder blocks use the requested activation residency, with identical DRAM/L1 outputs in all compared cases. These are synthetic correctness checks, not full-model or performance results.

## What ran

- Source commit: `c43e6396b0` on `data-placement`. No production or cost-model changes were needed.
- Hardware/runtime: same single Wormhole chip and existing Metalium environment as the [component checks](RESULTS.md#tested-configuration), with no fabric and no resets.
- Configuration: production `ModelArgs` with local Llama-3.2-1B-Instruct config, dummy weights, one layer, batch 1, 2,048 hidden width, 8,192 MLP width, 32 query heads, 8 KV heads and 64 dimensions per head. No pretrained weights/tokenizer were loaded.
- BF16 tensor precision and HiFi4 op settings, with the decoder norm’s existing compute configuration; HF-style rotary embeddings. The default Meta/fused-QK path and performance precision are not tested by this suite.
- Existing memory-first selector and the unique legal `1x1` placement. Reference and optimized attention/MLP implementations both execute real kernels.
- External paged K/V caches: 8 pages of 32 tokens, identity page table, 256-token capacity, initially zero. Separate eager/trace caches are reset to identical state after trace warmup and capture.
- Weight seed `20261029`; input seed `9000 + step`. Inputs are explicitly supplied synthetic tensors rather than autoregressively generated tokens.
- CPU math independently performs Q/K/V projections, HF rotation, grouped-query causal attention and output projection. For decoder cases it also computes both norms, both residual additions and the gated MLP. Rotary frequencies use the repository’s `precompute_freqs` helper.
- The full production `TransformerBlock` is constructed for decoder cases. This is one decoder block, not the complete Transformer model, embedding or LM head.

## Results

| Component | Implementation | Memory | Decode positions | Eager steps | Trace replays | Minimum output CPU PCC | Minimum KV CPU PCC | DRAM/L1 max absolute difference |
|---|---|---|---|---:|---:|---:|---:|---:|
| attention | optimized | dram | 0–3 | 4 | 4 | 0.999877751 | 0.999997079 | baseline |
| attention | optimized | l1 | 0–3 | 4 | 4 | 0.999877751 | 0.999997079 | 0.0 |
| attention | reference | dram | 0–3 | 4 | 4 | 0.999877751 | 0.999997079 | baseline |
| attention | reference | l1 | 0–3 | 4 | 4 | 0.999877751 | 0.999997079 | 0.0 |
| decoder | optimized | dram | 0–3 | 4 | 4 | 0.999912322 | 0.999988317 | baseline |
| decoder | optimized | l1 | 0–3 | 4 | 4 | 0.999912322 | 0.999988317 | 0.0 |
| decoder | reference | dram | 0–3 | 4 | 4 | 0.999912322 | 0.999988317 | baseline |
| decoder | reference | l1 | 0–3 | 4 | 4 | 0.999912322 | 0.999988317 | 0.0 |
| decoder | reference | dram | 0–35 | 36 | 36 | 0.999858439 | 0.999981463 | baseline |
| decoder | reference | l1 | 0–35 | 36 | 36 | 0.999858439 | 0.999981463 | 0.0 |

Every case checks finite values and output/used-KV Pearson correlation ≥ 0.99 against CPU math. The future, unused cache region must remain zero after every step. Actual norm, linear, elementwise and residual outputs are inspected where applicable; mandatory head/rotary/SDPA staging is outside the selected activation-stream contract.

Each trace captures a production forward call, including device-indexed rotary lookup. Input tensors, current positions and rotary indices are copied into persistent buffers before every replay. All replay outputs match the corresponding eager outputs exactly; cache contents are also checked against CPU history at every replay. Positions 31→32 exercise a new physical KV page.

DRAM/L1 comparisons use equal-length trajectories and `rtol=0.05, atol=0.03`; the observed maximum difference was zero. These thresholds validate this synthetic workload and do not establish pretrained-model quality.

[Canonical result JSON](decoder-results.json) preserves per-position metrics and observed memory configurations. Raw logs, individual JSON and output tensors remain locally under `generated/` and are Git-ignored. The harness SHA-256 in every case matches the frozen [BF16/HF harness snapshot](snapshots/synthetic_decoder_bf16_hf.py). The current harness adds an optional execution profile for subsequent checks.

## Reproduce

Use the configured environment from [the component report](RESULTS.md#reproduce). For example:

```bash
env PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
  TT_METAL_HOME=/home/abhi/tt-metal TT_METAL_RUNTIME_ROOT=/home/abhi/tt-metal \
  TT_METAL_CACHE=/home/corey/.cache/tt-metal-residency \
  TT_CACHE_PATH=/home/corey/.cache/tt-residency-tensors ARCH_NAME=wormhole_b0 \
  PYTHONPATH=/home/corey/tt-metal-mapper HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  timeout --signal=TERM --kill-after=10s 300s \
  /home/abhi/miniforge3/envs/metalium/bin/python \
  experiments/activation_residency/synthetic_decoder.py \
  --component decoder --implementation reference --memory dram --steps 36 \
  --output experiments/activation_residency/generated/new-decoder-dram.json
```

Run L1 in a separate process with `--memory l1`, a new output filename, and `--baseline experiments/activation_residency/generated/new-decoder-dram.pt`. Keep the component, implementation and step count identical. Use `--component attention`, `--implementation optimized`, and/or `--steps 4` for the other cases. The shared hardware lock and idle-device check run before device open; the harness does not reset devices.

## Review and remaining scope

Independent agent `verify_completed_residency` checked the harness, all ten JSON files and logs read-only. It confirmed the counts, matching harness hashes, identical DRAM/L1 outputs, dynamic trace buffer updates, fresh trace cache state, CPU history checks and page-boundary coverage. No blocking defect was found for this scope.

Not covered by this BF16/HF suite: prefill in attention/the complete block, full Transformer integration (embedding/final norm/LM head), default Meta/fused-QK rotary path, performance precision, Gemma, distributed normalization, multi-chip collectives and fractured-residual paths, capacity limits or performance. The runtime emitted existing topology, shared-memory telemetry, tile-layout and Wormhole HiFi4 warnings; no hardware correctness claim beyond the checked cases is inferred from their absence/presence.

A subsequent [normal rotary/performance-profile check](DEFAULT_PROFILE_RESULTS.md) passed the native Meta/fused-QK and performance-precision cases. These results are kept separate from the BF16/HF evidence above.
