#!/usr/bin/env python3
"""Audit stage counters and trace packaging; retain compressed raw evidence."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.tt_transformers.tt.auto_shard.cost_model import mlp_execution as model

NAMES = dict(
    control_forward="stage-control-forward1",
    control_reverse="stage-control-reverse1",
    profiler_forward="stage-profiler-forward1",
    profiler_reverse="stage-profiler-reverse1",
    burst_forward="stage-burst-forward1",
    burst_reverse="stage-burst-reverse1",
    packed_forward="stage-packed-forward2",
    packed_reverse="stage-packed-reverse2",
    matched_forward="stage-matched-forward1",
    matched_reverse="stage-matched-reverse1",
)


def union_length(intervals):
    if not intervals:
        return 0
    ordered = sorted(intervals)
    if any(end <= start for start, end in ordered):
        raise ValueError("Invalid timestamp interval")
    start, end = ordered[0]
    total = 0
    for left, right in ordered[1:]:
        if left > end:
            total += end - start
            start, end = left, right
        else:
            end = max(end, right)
    return total + end - start


def timeline(programs, replays, programs_per_replay):
    if len(programs) != replays * programs_per_replay:
        raise ValueError("Incomplete counter program coverage")
    keys = {(p["chip"], p["runtime_id"], p["trace_id"], p["trace_counter"]) for p in programs}
    if len(keys) != len(programs):
        raise ValueError("Duplicate counter records")
    if len({(p["chip"], p["trace_id"]) for p in programs}) != 1:
        raise ValueError("Mixed device/trace counters")
    groups = {}
    scales = []
    for p in programs:
        k = p["analyses"]["DEVICE KERNEL DURATION [ns]"]
        if not (0 <= k["start_cycle"] < k["end_cycle"] < 2**63 and k["duration_ns"] > 0):
            raise ValueError("Invalid kernel timestamp/duration")
        scales.append(k["duration_ns"] / (k["end_cycle"] - k["start_cycle"]))
        groups.setdefault(p["trace_counter"], []).append(k)
    if len(groups) != replays or any(len(v) != programs_per_replay for v in groups.values()):
        raise ValueError("Incomplete per-replay counter coverage")
    scale = statistics.median(scales)
    if max(abs(s - scale) / scale for s in scales) > 0.01:
        raise ValueError("Inconsistent native counter clock scale")
    ordered = []
    for counter, kernels in groups.items():
        intervals = [(k["start_cycle"], k["end_cycle"]) for k in kernels]
        start, end = min(i[0] for i in intervals), max(i[1] for i in intervals)
        ordered.append(
            dict(
                counter=counter,
                start_cycle=start,
                end_cycle=end,
                kernel_sum_us=sum(k["duration_ns"] for k in kernels) / 1000,
                kernel_union_us=union_length(intervals) * scale / 1000,
                device_span_us=(end - start) * scale / 1000,
            )
        )
    ordered.sort(key=lambda r: r["start_cycle"])
    gaps = [(b["start_cycle"] - a["end_cycle"]) * scale / 1000 for a, b in zip(ordered, ordered[1:])]
    all_intervals = [(k["start_cycle"], k["end_cycle"]) for group in groups.values() for k in group]
    span = (ordered[-1]["end_cycle"] - ordered[0]["start_cycle"]) * scale / 1000
    return dict(
        replays=replays,
        programs_per_replay=programs_per_replay,
        ns_per_cycle=scale,
        kernel_union_us_per_replay=union_length(all_intervals) * scale / 1000 / replays,
        kernel_sum_us_per_replay=statistics.mean(r["kernel_sum_us"] for r in ordered),
        device_span_us_per_replay=span / replays,
        inter_replay_gaps_us=gaps,
        replay_details=ordered,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--raw-output", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    if opts.output.exists():
        raise FileExistsError(opts.output)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    if opts.raw:
        raw = json.loads(gzip.decompress(opts.raw.read_bytes()))
    else:
        assert opts.directory is not None and opts.raw_output is not None and not opts.raw_output.exists()
        paths = {name: opts.directory / (stem + ".json") for name, stem in NAMES.items()}
        raw = dict(
            collections={name: json.loads(p.read_text()) for name, p in paths.items()},
            collection_sha256={name: sha(p) for name, p in paths.items()},
            source_commit="7ab5b05670",
            production_profile_sha256={
                str(p.relative_to(ROOT)): sha(p) for p in (Path(model.__file__).parent / "calibration").glob("*.json")
            },
        )
        opts.raw_output.write_bytes(gzip.compress((json.dumps(raw, separators=(",", ":")) + "\n").encode(), mtime=0))
    for name, digest in raw["production_profile_sha256"].items():
        assert sha(ROOT / name) == digest
    runtime, arch = None, None
    stage_source = Path(__file__).with_name("profile_mlp_stages.py")
    statuses = {}
    collections = raw["collections"]
    for name, data in collections.items():
        encoded = (json.dumps(data, indent=2) + "\n").encode()
        assert hashlib.sha256(encoded).hexdigest() == raw["collection_sha256"][name]
        assert data["status"] == "completed" and data["source_sha256"] == sha(stage_source)
        assert data["execution_sources"] == model.execution_sources()
        if runtime is None:
            runtime, arch = data["runtime_sha256"], data["arch"]
        assert (data["runtime_sha256"], data["arch"]) == (runtime, arch)
        assert data["worker_grid"] == [8, 8] and data["capacity"] == 1465568
        assert data["profiled"] == name.startswith(("profiler", "burst"))
        assert data["reverse"] == name.endswith("reverse")
        if name.startswith("burst"):
            assert data["trace_replays_per_sample"] == 50
            assert data["wrapper_sha256"] == sha(Path(__file__).with_name("profile_mlp_burst.py"))
        if name.startswith(("packed", "matched")):
            assert data["mlps_per_trace"] == 10
            assert data["wrapper_sha256"] == sha(Path(__file__).with_name("profile_mlp_packed.py"))
        if name.startswith("matched"):
            assert data["matched_total_work"] and data["trace_replays_per_block"] == {"1": 1, "50": 5, "200": 20}
            assert set(data["execute_trace_calls_by_id"].values()) == {131}
            assert len(data["execute_trace_calls_by_id"]) == 4
            assert data["controller_sha256"] == sha(Path(__file__).with_name("profile_mlp_matched.py"))
        assert len(data["rows"]) == (4 if name.startswith(("burst", "packed", "matched")) else 30)
        statuses[name] = dict(Counter(r["status"] for r in data["rows"]))
        for row in data["rows"]:
            if row["status"] != "passed":
                continue
            assert (
                row["pcc"] >= 0.999
                and row["nrmse"] <= 0.05
                and row["cpu_nrmse_increase"] <= 0.01
                and row["trace_eager_exact"]
            )
            assert len(row["isolated_stages"]) == 3
            for burst in row.get("trace_bursts", {}).values():
                assert len(burst["samples_ms"]) == 5 and statistics.median(burst["samples_ms"]) == burst["median_ms"]
    keys = lambda row: (row["dim"], row["hidden"], row["candidate"])
    indices = {name: {keys(row): row for row in data["rows"]} for name, data in collections.items()}
    cases = []
    for key, control in indices["control_forward"].items():
        rows = [
            indices[name][key]
            for name in ("control_forward", "control_reverse", "profiler_forward", "profiler_reverse")
        ]
        assert len({r["status"] for r in rows}) == 1
        if control["status"] != "passed":
            continue
        native = rows[2:]
        stage_names = [(s["operation"], s["index"]) for s in native[0]["isolated_stages"][0]]
        stage_summary = []
        nprograms = []
        for j, label in enumerate(stage_names):
            stages = [repeat[j] for row in native for repeat in row["isolated_stages"]]
            assert all((s["operation"], s["index"]) == label for s in stages)
            counts = {len(s["programs"]) for s in stages}
            assert len(counts) == 1
            nprograms.append(next(iter(counts)))
            times = [
                sum(p["analyses"]["DEVICE KERNEL DURATION [ns]"]["duration_ns"] for p in s["programs"]) / 1000
                for s in stages
            ]
            stage_summary.append(
                dict(
                    operation=label[0],
                    index=label[1],
                    median_kernel_us=statistics.median(times),
                    min_kernel_us=min(times),
                    max_kernel_us=max(times),
                    core_counts=sorted({p["cores"] for s in stages for p in s["programs"]}),
                    inputs=stages[0]["inputs"],
                    program_config=stages[0]["program_config"],
                )
            )
        traces = [
            dict(wall_us=t["wall_ms"] * 1000, **timeline(t["programs"], 1, sum(nprograms)))
            for row in native
            for t in row["profiled_traces"]
        ]
        case = dict(
            dim=key[0],
            hidden=key[1],
            candidate=key[2],
            control_us_per_mlp={
                count: [r["trace_bursts"][count]["median_ms"] * 1000 for r in rows[:2]] for count in ("1", "50", "200")
            },
            profiled_stages=stage_summary,
            profiled_single_traces=traces,
        )
        if key in indices["burst_forward"]:
            case["profiled_bursts"] = [
                dict(wall_us_per_mlp=t["wall_ms"] * 1000 / 50, **timeline(t["programs"], 50, sum(nprograms)))
                for name in ("burst_forward", "burst_reverse")
                for t in indices[name][key]["profiled_traces"]
            ]
            packed = [indices[name][key] for name in ("packed_forward", "packed_reverse")]
            assert all(r["status"] == "passed" for r in packed)
            case["packed_us_per_mlp"] = {
                count: [r["trace_bursts"][count]["median_ms"] * 1000 / 10 for r in packed]
                for count in ("1", "50", "200")
            }
            matched = [indices[name][key] for name in ("matched_forward", "matched_reverse")]
            assert all(r["status"] == "passed" for r in matched)
            case["matched_work_us_per_mlp"] = {
                count: [r["trace_bursts"][count]["median_ms"] * 1000 for r in matched] for count in ("50", "200")
            }
        cases.append(case)
    assert len(cases) == 26
    result = dict(
        status="passed",
        runtime_sha256=runtime,
        arch=arch,
        cases=cases,
        status_counts=statuses,
        raw_sha256=sha(opts.raw or opts.raw_output),
        collection_sha256=raw["collection_sha256"],
        analysis_source_sha256=sha(Path(__file__)),
        production_profiles_unchanged=True,
        limitations=[
            "Synthetic weights and one input seed; no full-model speedup claim.",
            "Profiling instrumentation affects timings; native counter gaps do not identify the exact host/prefetch/dispatch mechanism.",
            "Eager stage attribution is isolated; it must not be substituted for intact trace execution.",
            "Packed traces change scheduling and allocation reuse; they are a diagnostic intervention, not a production optimization.",
        ],
    )
    opts.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "Counter coverage, raw timing medians, numerical gates and source/profile hashes passed for",
        len(cases),
        "cases.",
    )


if __name__ == "__main__":
    main()
