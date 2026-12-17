# Qwen2.5-7B DRAM trace restoration diagnosis

The four-chip 1×4 Qwen2.5-7B DRAM admission failed its eager-versus-trace
logit gate at token 128 (PCC 0.195347, NRMSE 1.127928). Five isolated
diagnostics used the same checkpoint, prompt, forced tokens, mesh, and 128-token
correctness run. They did not enter calibration or change numerical gates.

| Diagnostic change | KV shards matching saved pre-capture state | Replay logits versus eager |
| --- | ---: | --- |
| Omit eager-only hidden downloads | Not checked | PCC 0.195347 at token 128 |
| Read logits produced during capture | Not checked | Capture **exact**; replay PCC 0.195347 |
| Read back caches after per-shard restoration | 56/224 | PCC 0.195347 |
| Retain per-shard host sources until sync | 56/224 | PCC 0.195347 |
| Copy a distributed host tensor into the parent mesh cache | **224/224** | **Exact at tokens 128, 191, 255; all snapshots exact** |

The first three devices had incorrect cache state after the old per-shard
restoration; the fourth matched. Retaining host tensor lifetimes did not fix
it. A whole-mesh copy, using the cache's head-sharded layout, restored every
shard and made the replay bitwise equal to eager. This locates the observed
Qwen7B failure in the **admission harness's trace-state restoration**, not in
the direct-L1 candidate. It does not by itself validate L1 placement or the
latency profile.

The harness now uses whole-mesh restoration when KV heads are sharded across
devices and retains the existing path for replicated caches. The changed
measurement source requires a fresh admission study. The compact
[diagnostic archive](qwen7-trace-restoration-diagnostics-20261128.tar.gz)
contains plans, result summaries, and cache readback metadata, excluding
weights and correctness tensors. SHA-256:
`558e69abc13232b806aa18cffa749de83aa2886586df20d2ba787cd7897c7ec5`.
