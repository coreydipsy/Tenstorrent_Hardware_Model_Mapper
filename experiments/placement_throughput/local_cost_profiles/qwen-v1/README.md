# Local placement cost profile: Qwen v1

`profile.json` contains a frozen, source-matched profile for the analytical
local placement correction. It was fit using Qwen2.5-1.5B and Qwen2.5-7B on
1x4 and 2x2 meshes at prompt lengths 256 and 768, then evaluated without
refitting at prompt length 1536.

The profile passed the project's accepted-close criterion for the measured
candidate set: DRAM attention, staged-L1 attention with QKV in DRAM, and
direct-L1 QKV. It is runtime opt-in:

```bash
export AUTO_SHARD_LOCAL_COST_PROFILE=/path/to/tt-metal-mapper/experiments/placement_throughput/local_cost_profiles/qwen-v1/profile.json
```

The profile is eligible only for the recorded models, meshes, runtime, and
execution source hashes. Its fitted attention kernel correction can rank
other legal candidates analytically, but this study did not calibrate MLP or
residual kernel terms, core-sharded L1/NoC bandwidth, or launch/sync cost
separately. The 190 GB/s local-transfer rate remains an analytical proxy.

The compact JSON artifacts in this directory preserve the calibration data,
per-cell results, and held-out selection results. Raw logs and model weights
remain in the ignored generated study directories.
