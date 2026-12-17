# Diagnose repeatability and refine local MLP latency estimates

## Questions

Does the 512/2048 error persist across device-open sessions and candidate orders?
Does it reflect an underestimated small-workload latency floor rather than input
seed noise? Can additional development data or an explicit floor improve frozen
predictions without degrading placement choices? Wall-clock trace latency includes
host dispatch and device work; this study cannot attribute cycles to a particular
kernel or prove a physical mechanism without device profiling.

## Development collection

Use three independent device-open/close sessions with two input seeds per shape.
Reverse shape order and non-baseline candidate order in the middle session;
always execute DRAM first because it supplies the numerical reference. Keep
existing numerical gates, production programs, five blocks of 50 trace replays,
single-chip batch-1 precision and idle-lock checks.

Repeated shapes: 512/2048 (known weak case), 1024/4096 and 3584/18944 (anchors).
New development pairs: 256/1024, 512/1024, 512/4096, 768/2048, 768/4096,
1024/2048, 1024/8192 and 1536/4096. All previously measured pairs, including old
hold-outs, become development evidence for this revision and lose unseen status.
Aggregate repeated sessions once per geometry/candidate so small shapes are not
overweighted. Report ranges across sessions and seed variability separately.

## Predeclared formulas and selection

Compare frozen v2, a relative-residual NNLS refit of its existing formula, and
a floor variant. For sharded candidates the floor variant predicts
`max(grid_intercept + shared_slope * quantized_weight_MB_per_core, grid_floor)`.
DRAM/L1 retain their affine formulas. Floors and coefficients are nonnegative.
The floor represents an empirical total-latency limit, not identified kernel time.
Use deterministic constrained fitting and leave-one-geometry-out diagnostics on
development data to choose between the two revised formulas by lowest mean
absolute relative error, subject to <=1% development selection regret. No extra
formula search after fresh evaluation. Prefer the simpler refit on an exact tie.

## Fresh evaluation (freeze before collecting)

Reserve these pairs, disjoint from all prior and new development geometries:
384/1536, 512/3072, 640/2560, 768/5120, 1024/5120, 1280/7680,
2048/6144 and 3072/15360. Run two new device sessions after freezing the chosen
formula and coefficients; alternate order as above. Both DRAM and L1 must pass
for every shape. Admit a candidate only if every measured seed/session passes
the unchanged numerical and trace/eager gates. Preserve all failures.

Require worst fresh latency error <=15%, <= frozen-v2 worst error on the same
data, mean absolute relative error <= frozen v2, and selection regret <=1% for
every fresh shape. Report per-session/seed regret and strict winners separately.
Also require reduced error on the repeated known weak case. Fresh-data failure
must remain a failure; do not refit using that set to claim success.

## Integration and verification

Keep old profiles byte-for-byte unchanged and defaults/manual precedence intact.
Only promote a passing formula as a new, explicitly versioned opt-in profile.
Reuse real-input eligibility only if execution sources/programs are unchanged;
verify both existing pretrained model domains with recorded real-input timing
data and fresh full-model selector runs before making profiles available.
Do not expand model/batch/mesh/runtime eligibility. If new formula support is
needed, preserve schema 1/2 behavior and reject malformed new coefficients.
CPU tests cover fitting/scoring consistency, profile schema validation, scope
guards, complete data and unchanged manual choices. Independently recompute
saved prediction metrics and check frozen hashes. No push or commit is requested
for this new work.
