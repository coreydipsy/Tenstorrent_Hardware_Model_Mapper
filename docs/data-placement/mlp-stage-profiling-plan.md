# Attribute the small-shape latency transition

The bounded refinement is committed as `7ab5b05670`. Its floors improve prediction
but do not identify which operation or runtime mechanism causes the discontinuity.
This task collects diagnostic evidence; it does not change or fit cost models.

Compare production MLP stages on matched-weight shapes 128/4096, 256/2048 and
1024/512, the known weak 512/2048 case, its faster neighbor 512/1024, and the
1024/4096 anchor. Use existing candidate policies and numerical gates. Record
clone/input conversion, gate/up/down linears, fused activation/product and output
staging, including selected program settings, padded geometry, dtype and memory.

First verify native device-profiler collection works on this installed binary.
Keep raw counter analysis names and units. Drain prior work before reading a
stage, so weight upload/warmup is not attributed to its kernels. Counter durations
must come from device timestamps, not Python call timing. Report unavailable
or incomplete data honestly and preserve failed attempts.

Run unprofiled controls with the existing median-of-five blocks of 50 warmed
trace replays. Compare burst lengths 1/50/200 on unprofiled execution to detect
dispatch or amortization effects. Profiled measurements use few isolated eager
operations and isolated trace replays, with profiler drains outside timed regions.
Do not equate eager stage sums with intact trace latency or fit profiled timings.
Repeat control and profiling sessions with reversed shape/non-baseline order.

Check numerical outputs and eager/trace agreement before interpreting a candidate.
Preserve rejections, feasibility filters, full traces, raw counters, source hashes,
runtime binary identity, grid/capacity and profiler environment. Keep the shared
idle lock and ownership checks; never reset devices for this experiment.

Only call a stage a likely cause if repeatable device-counter differences support
the observation and instrumented/uninstrumented controls are understood. If the
gap is chiefly outside device kernels, investigate trace/dispatch scheduling
instead. If profiling changes the regime or yields incomplete coverage, limit
the conclusion accordingly. Keep existing profiles/defaults unchanged and leave
new diagnostic work uncommitted. No push.

## Follow-up after the first controls

The first controls show that the weak case changes substantially with trace
burst length, while its faster neighbor is stable. Add a diagnostic 50-replay
native-counter burst for those two shapes, DRAM and 8-core sharding, in both
orders. Reuse the same MLP trace unchanged and synchronize after enqueuing the
50 replays. Require complete per-replay program counters before interpreting
inter-program or inter-replay gaps. Record this wrapper and its batch size
explicitly; do not mix its whole-burst wall time with per-replay times.

## Packaging intervention after complete burst counters

The complete native burst contains periodic roughly 200-us inter-replay gaps on
the weak case, absent on its fast neighbor. Compare a trace containing ten calls
to the unchanged production MLP against the one-call trace, with forward/reverse
unprofiled sessions. Each call retains its input clone and output lifetime; the
last output must exactly match eager execution. Record MLPs per trace and divide
whole-trace timing by ten when reporting per-MLP latency. This tests trace packaging
without altering kernels, precision, policies or the fitted profiles.

For the causal comparison, match total work explicitly: 50 one-MLP replays versus
5 ten-MLP replays, and 200 versus 20. Record the actual trace-enqueue counts. The
initial same-replay-count packing runs have different total work and remain
supporting diagnostics, rather than the primary matched-work comparison.
