# Qwen2.5-7B 1×4 admission after KV restore correction

The prior Qwen7B DRAM eager/trace mismatch was a measurement-harness restore
failure. TTNN reported the cache's *local* shape `[64,1,64,128]`, so a check
for a four-head global shape missed the whole-mesh branch. The worker now uses
the attention sharding plan: four head shards, one model shard, four devices.

On the fresh source identity, DRAM eager/trace passed at 128 and 2048 tokens.
At 128 tokens, all 675 checked logits and cache snapshots were exact; token
128 logits had PCC 1.0 and NRMSE 0.0. The trace result recorded `whole_mesh`
restoration. The safer L1 attention path (`r_dram__a_l1__m_dram`) also passed
the unchanged numerical and exact trace gates at both prompt lengths.

Direct-L1 QKV (`r_dram__a_l1_qkv_l1__m_dram`) failed the eager numerical gate
at `hidden/191/11/device0`: PCC 0.998658 and NRMSE 0.052231, versus required
PCC ≥ 0.999 and NRMSE ≤ 0.05. It was rejected and is excluded from Qwen7B
latency calibration. This result does not imply the other L1 path failed.

The compact [admission archive](qwen7-1x4-sharding-restoration-admission-20261128.tar.gz)
contains the manifest, probe, trajectories, admission decision, run specs,
result summaries, and supervisor log. It excludes weights, converted caches,
and correctness tensor dumps. SHA-256:
`4ab56ce02d0cebdb09f0a8d5ea2642ada31464b1286e45be03c655442a72ea66`.

The Qwen1.5B paired timing repeat is running separately. The serial follow-up
will fit and validate Qwen7B DRAM versus safer L1 using only admitted data.
