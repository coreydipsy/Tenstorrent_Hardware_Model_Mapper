# Default rotary and performance-precision validation

Passed **four single-chip decoder configurations**: reference/optimized implementations × DRAM/L1 activation residency. Each executed 36 eager decode positions and 36 changing-input trace replays, for **144 eager positions and 144 trace replays**. DRAM and L1 outputs were identical in both implementations.

## What changed from the previous test

The [previous attention/decoder suite](DECODER_RESULTS.md) used explicit BF16 precision and HF-style rotary. This focused check uses the existing production `DecodersPrecision.performance` profile and default Meta-style rotary with fused Q/K handling. It does not introduce a new precision setting or modify production code.

Actual settings recorded at runtime:

| Item | Setting |
|---|---|
| Rotary | `use_hf_rope=False`, `use_qk_fused=True`; production `RotarySetup` |
| Gate/up MLP weights | BFP4 (`BFLOAT4_B`) |
| Down MLP, attention weights and KV cache | BFP8 (`BFLOAT8_B`) |
| Collective dtype | BFP8 |
| Activations | Native mixed/inherited profile; no forced BF16 activation override |
| Mesh | One Wormhole chip, no fabric |
| Selector | Existing memory-first objective, unique single-chip placement |

Same synthetic Llama-3.2-1B-shaped block: 2048 hidden width, 8192 MLP width, 32 query heads, 8 KV heads, 64 head dimension, one request, one production `TransformerBlock`. Page size 32, capacity 256 tokens, positions 0–35, deterministic weight/input seeds as in the previous suite. The CPU reference uses adjacent-pair Meta rotation; fused Q/K receive duplicated position indices. Eager and trace caches start from identical zero state, including reset after capture.

The existing Metalium runtime and hardware from [the first report](RESULTS.md#tested-configuration) were reused. Production source commit is `c43e6396b0`; the historical harness hash is stored in every case; its exact source is preserved in [this snapshot](snapshots/synthetic_decoder_default_profile.py). No production code, cost-model changes or resets were needed.

## Results

| Implementation | Memory | Eager steps | Trace replays | Minimum output CPU PCC | Minimum KV CPU PCC | DRAM/L1 max absolute difference |
|---|---|---:|---:|---:|---:|---:|
| optimized | dram | 36 | 36 | 0.996143401 | 0.999903440 | baseline |
| optimized | l1 | 36 | 36 | 0.996143401 | 0.999903440 | 0.0 |
| reference | dram | 36 | 36 | 0.996143401 | 0.999903440 | baseline |
| reference | l1 | 36 | 36 | 0.996143401 | 0.999903440 | 0.0 |

Every eager output and used KV history passed the existing correlation threshold ≥ 0.99 against CPU math. Future cache entries remained zero. Every changing-input/position trace output matched eager exactly. Both memory policies crossed token 31→32 correctly. Observed selectable norm/linear/elementwise/residual outputs used requested memory; kernel-required staging was preserved.

Performance quantization reduces CPU-reference agreement compared with the all-BF16 experiment. That reduction appears under both policies; changing residency introduced no observed output difference. This synthetic correlation check is not pretrained-model quality validation. No throughput/latency benchmark was performed.

[Canonical per-position results](default-profile-results.json) include actual dtype settings, memory observations and harness hashes. Local raw logs, individual JSON and output `.pt` files remain under `generated/` and are Git-ignored.

## Reproduce

Use the same configured environment and idle-device precautions as [the decoder test](DECODER_RESULTS.md#reproduce), adding the explicit profile:

```bash
python experiments/activation_residency/synthetic_decoder.py \
  --component decoder --implementation reference --memory dram --steps 36 \
  --profile default_performance \
  --output experiments/activation_residency/generated/new-default-dram.json
```

The `python` above must be the configured Metalium interpreter with the branch on `PYTHONPATH`. Run L1 separately with `--memory l1`, a new output path, and `--baseline .../new-default-dram.pt`. Repeat with `--implementation optimized`. Baselines must match profile and trajectory length.

## Independent review

Agent `verify_completed_residency` reviewed the per-file guide, test extension,
all four JSON records and raw logs read-only. It confirmed the 144/144 counts,
position sequences, source hashes, native profile metadata, numerical results
and exact DRAM/L1 equality, with no blocking findings. It did not rerun hardware.

## Conclusion and boundaries

This closes the recommended focused single-chip decode check for manual activation selection: both the BF16/HF path and native rotary/performance path execute correctly for the recorded synthetic workloads. It is sufficient to move on within that stated scope rather than exhaustively test every model and mesh now.

Remaining separate work includes multi-chip execution and fractured residuals, other models/Gemma, prefill/full Transformer integration, allocation-limit testing and pretrained-model quality. Existing runtime topology/telemetry/tile warnings also remain outside the scope of this feature. No claim of general L1 capacity safety or performance benefit is made.
