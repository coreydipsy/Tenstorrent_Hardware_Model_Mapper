# Joint mesh and local placement

Running `MESH_DEVICE=AUTO` now ranks complete plans before the mesh is opened.
Set `AUTO_SHARD_JOINT_SELECTION=0` to use the previous mesh-first selector.
An explicit manual activation policy or independent local cost-model selector
keeps its existing path. `FORCE_MESH=1x4` limits the current local
capability scope to the working four-chip line. The joint ranking uses the
existing analytical compute and cross-chip communication estimate for every
legal weight pair. Strictly admitted local layouts can enter that search
without a model-specific latency profile; DRAM remains available on every
feasible mesh.

The [default-path hardware smoke](results/joint-default-smoke-20261130.md)
confirmed this behavior with the joint flag unset: Qwen2.5-1.5B selected and
executed L1 residual, attention, and MLP placement on every decoder layer.

The profile-free local term is an activation-traffic roofline. Relative to the
DRAM decoder baseline, it subtracts one DRAM write and read for each role in
L1, and charges DRAM/L1 boundaries, required DRAM QKV staging, and core-layout
conversions. The decoder's padded 32-row activation shape supplies the bytes;
the current Wormhole interleaved DRAM rate is 190 GB/s (installed Metalium
`tech_reports/LLMs/llms.md`, section 4.6.1). This is an estimated ranking
term, not a promise that L1 wins or a substitute for execution checks. It does
not add whole-decoder compute or cross-chip collectives a second time.

Numerical admission is separate from latency: the profile-free path currently
includes only the model, 1×4 weight-pair and local-layout combinations that
passed the strict decoder checks. Qwen2.5-1.5B has the eight interleaved
residency combinations; Qwen2.5-7B has the admitted interleaved options and
its 4-core/block-2 MLP layouts; Qwen3-8B and Mistral-7B have admitted
interleaved and 4/8-core Wo attention layouts. The 2-core Wo envelope was
rejected. Runtime construction rechecks the selected policy, geometry, L1
capacity, execution scope, and weight pair without reranking. Unsupported
models, weight pairs, meshes, batch/DP paths and experimental-quality layouts
retain their existing admission boundaries.

`AUTO_SHARD_JOINT_PROFILES=/path/to/index.json` optionally names a JSON list of
validated block-profile paths. Relative entries resolve beside the index:

```json
["/path/to/1x4/pair-a/profile-validated.json", "/path/to/1x4/pair-b/profile-validated.json", "/path/to/2x2/profile-validated.json"]
```

A profile-derived local candidate is admitted only when the profile matches the checkpoint,
model, mesh, source hashes, runtime binary, host, workload, timing boundary,
sampling/trace mode, and supported block-selector scope. The calibration must
record the exact attention and MLP weight placements; the joint selector applies
its latency correction only to that pair. Decoder precision is checked before
device open; device IDs, core grid, and capacity are rechecked afterward. A mismatch then fails
the pinned plan instead of selecting a different policy. Experimental
width-sharded attention additionally needs
`AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY=1`.

Several profiles may match one mesh if they record different attention/MLP
weight pairs. A duplicate matching profile for the same pair is rejected as
ambiguous. The latency-oriented `analytical` objective can use local corrections
from profiles calibrated with `--objective analytical`; objective identity must
match exactly. A matching measured candidate supersedes its profile-free
estimate; candidates absent from the profile still use the analytical term if
strictly admitted. The existing study runner defaults to `memory_first` when
that option is omitted. Local execution still requires batch 1 and DP 1, so
larger batches and DP replicas retain the analytical DRAM baseline until their
local execution paths have been validated.

A historical four-chip Qwen2.5-1.5B smoke on the earlier source ran the opt-in
`analytical` selector with `FORCE_MESH=1x4`, no local profile, a 128-token
prompt, and four decode tokens. The test passed; the selected plan used DRAM
activations and pinned attention `(None, 1)` and MLP `(1, None)` weight
placements on every layer. This checks plan propagation and execution, not
calibrated L1 ranking or throughput. The run log is
`/tmp/tt-joint-qwen15-smoke-20261110.log` on the TT host.

For a measured candidate, the joint estimate is

`analytical_DRAM_seconds + (candidate_TPOT_ms - matched_DRAM_TPOT_ms) × (decode_steps - 1) / 1000`.

The matched whole-decoder difference includes local execution and layout
conversion. The DRAM analytical option has zero correction on every mesh.
Existing Auto-Shard behavior is unchanged when joint selection is off. Manual
activation overrides take precedence over local-profile selection; the
independent block and MLP cost-model selectors cannot run simultaneously with
joint selection.

The first profile-free local milestone is fixed 1×4 selection and exact
execution. The [Qwen2.5-1.5B smoke](results/joint-analytical-profile-free-smoke-20261130.md)
selected all three activation roles in L1 without a latency profile and
observed that policy on all 28 layers. The old source-bound profiles are
development evidence after this
source change; they are not loaded against the new hashes. Broader mesh and
TP/DP local capability needs separate numerical execution admission, not an
exact latency profile for each model. Hardware measurements remain useful for
checking ranking error and refining device-level constants.
