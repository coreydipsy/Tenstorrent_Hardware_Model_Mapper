#!/usr/bin/env python3
"""Paired, non-calibration diagnostic of direct-L1 automatic placement."""

import argparse
import json
from pathlib import Path
import shutil
import statistics
import time

from experiments.placement_throughput import block_placement as study
from experiments.placement_throughput import retry_heartbeat_study as retry


LENGTH = 768
BASELINE = "r_dram__a_dram__m_dram"
L1_SAFE = "r_dram__a_l1__m_dram"
DIRECT = "r_dram__a_l1_qkv_l1__m_dram"
ORDERS = (
    (BASELINE, DIRECT, "automatic", L1_SAFE),
    (L1_SAFE, "automatic", DIRECT, BASELINE),
    (DIRECT, BASELINE, L1_SAFE, "automatic"),
    ("automatic", L1_SAFE, BASELINE, DIRECT),
)


def prepare(source, directory, repetitions, refresh_worker_source=False):
    manifest = study.read(source / "manifest.json")
    if manifest["sources"] != study.model.execution_sources():
        raise RuntimeError("Frozen execution source identity changed; use a new calibration study")
    current_measurement = study.measurement_sources()
    if manifest["measurement_sources"] != current_measurement:
        worker = str(study.WORKER.relative_to(study.ROOT))
        changed = {name for name in set(manifest["measurement_sources"]) | set(current_measurement)
                   if manifest["measurement_sources"].get(name) != current_measurement.get(name)}
        if not refresh_worker_source or changed != {worker}:
            raise RuntimeError("Frozen measurement source identity changed; use a new calibration study")
    if not study.read(source / "admission.json")["complete"]:
        raise RuntimeError("Source study lacks completed admission")
    profile_path = source / "profile-provisional.json"
    profile = study.model.load_profile(profile_path, require_validated=False)
    if set((BASELINE, L1_SAFE, DIRECT)) - set(profile["coefficients"]):
        raise RuntimeError("Source profile lacks a diagnostic candidate")
    if not (source / "freeze.json").exists() or study.read(source / "freeze.json")["profile_sha256"] != study.model.file_sha(profile_path):
        raise RuntimeError("Source provisional profile is not frozen")
    if directory == source or source in directory.parents:
        raise ValueError("Diagnostic must be outside the calibration directory")
    directory.mkdir(parents=True, exist_ok=True)
    for relative in ("probe.json", "profile-provisional.json",
                     f"prompts/{LENGTH}.json", f"trajectories/{LENGTH}.json"):
        old, new = source / relative, directory / relative
        new.parent.mkdir(parents=True, exist_ok=True)
        if new.exists():
            if study.model.file_sha(new) != study.model.file_sha(old):
                raise RuntimeError(f"Diagnostic input changed: {new}")
        else:
            shutil.copy2(old, new)
    # A diagnostic can exercise a repaired measurement worker against an older
    # frozen profile. Never alter the source study or present this as calibration.
    diagnostic_manifest = dict(manifest, measurement_sources=current_measurement)
    manifest_path = directory / "manifest.json"
    if manifest_path.exists() and study.read(manifest_path) != diagnostic_manifest:
        raise RuntimeError("Diagnostic manifest changed on resume")
    study.save(manifest_path, diagnostic_manifest)
    plan = {
        "kind": "paired_direct_l1_diagnostic_not_calibration",
        "source_directory": str(source),
        "source_manifest_sha256": study.model.file_sha(source / "manifest.json"),
        "source_measurement_sources": manifest["measurement_sources"],
        "diagnostic_measurement_sources": current_measurement,
        "profile_sha256": study.model.file_sha(profile_path),
        "length": LENGTH,
        "repetitions": repetitions,
        "orders": [list(ORDERS[i % len(ORDERS)]) for i in range(repetitions)],
    }
    path = directory / "diagnostic-plan.json"
    if path.exists() and study.read(path) != plan:
        raise RuntimeError("Diagnostic plan changed on resume")
    study.save(path, plan)
    return diagnostic_manifest


def spec(directory, manifest, name, repetition):
    if name == "automatic":
        profile = directory / "profile-provisional.json"
        return study.spec_for(
            directory, manifest, "automatic", None, LENGTH, repetition,
            profile=str(profile.resolve()),
            profile_sha256=study.model.file_sha(profile),
            experimental_profile=True,
        )
    return study.spec_for(directory, manifest, "timing", name, LENGTH, repetition)


def run_one(directory, manifest, worker_spec, max_retries):
    while True:
        try:
            state = study.run_child(directory, manifest, worker_spec)
            study.check_identity(manifest, state["result"]["identity"], directory)
            return state
        except RuntimeError:
            failures = retry.failed_heartbeat_runs(directory)
            if len(failures) != 1:
                raise
            run_id = study.model.digest(dict(manifest=study.model.digest(manifest), spec=worker_spec))[:24]
            if failures[0].name != run_id:
                raise RuntimeError("A different run failed; inspect before resuming")
            archive = retry.archive_and_retry(failures[0], max_retries)
            print(f"Archived ETH heartbeat failure: {archive}", flush=True)
            time.sleep(5)


def summarize(directory, repetitions):
    rows = []
    results_by_pair = {}
    manifest = study.read(directory / "manifest.json")
    saved = list(study.result_rows(directory))
    for repetition in range(repetitions):
        for name in ORDERS[repetition % len(ORDERS)]:
            states = [s for s in saved if s["spec"] == spec(directory, manifest, name, repetition)]
            if len(states) != 1:
                raise ValueError(f"Missing diagnostic result: repetition={repetition}, candidate={name}")
            result = states[0]["result"]
            if result["timed_steps"] != 127 or len(result["per_step_ms"]) != 127:
                raise ValueError("Invalid diagnostic timing result")
            results_by_pair[repetition, name] = result
            rows.append({
                "repetition": repetition, "candidate": name, "tpot_ms": result["tpot_ms"],
                "per_step_median_ms": statistics.median(result["per_step_ms"]),
                "per_step_max_ms": max(result["per_step_ms"]),
                "decision": result.get("decision"),
            })
    pairs = []
    for repetition in range(repetitions):
        automatic, direct = results_by_pair[repetition, "automatic"], results_by_pair[repetition, DIRECT]
        if automatic["decision"]["candidate"] != DIRECT:
            raise ValueError("Frozen automatic profile did not select direct L1")
        for key in ("policy", "layout_observations", "weight_placements", "identity", "positions", "feature_mb"):
            if automatic[key] != direct[key]:
                raise ValueError(f"Automatic and manual direct L1 disagree on {key}")
        values = {r["candidate"]: r["tpot_ms"] for r in rows if r["repetition"] == repetition}
        pairs.append({"repetition": repetition,
                      "automatic_vs_direct": values["automatic"] / values[DIRECT] - 1,
                      "automatic_vs_dram": values["automatic"] / values[BASELINE] - 1,
                      "direct_vs_dram": values[DIRECT] / values[BASELINE] - 1})
    report = {"kind": "diagnostic_not_profile_validation", "rows": rows, "paired_ratios": pairs,
              "median_paired_ratios": {k: statistics.median(p[k] for p in pairs) for k in
                                        ("automatic_vs_direct", "automatic_vs_dram", "direct_vs_dram")}}
    study.save(directory / "diagnostic-results.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=8)
    parser.add_argument("--max-heartbeat-retries", type=int, default=3)
    parser.add_argument("--refresh-worker-source-for-diagnostic", action="store_true")
    args = parser.parse_args(argv)
    if args.repetitions < 1 or args.max_heartbeat_retries < 1:
        parser.error("Repetitions and retry count must be positive")
    source, directory = args.source.resolve(), args.directory.resolve()
    manifest = prepare(source, directory, args.repetitions, args.refresh_worker_source_for_diagnostic)
    for repetition in range(args.repetitions):
        for name in ORDERS[repetition % len(ORDERS)]:
            state = run_one(directory, manifest, spec(directory, manifest, name, repetition), args.max_heartbeat_retries)
            print(f"PASS repetition={repetition} candidate={name} tpot_ms={state['result']['tpot_ms']:.4f}", flush=True)
    report = summarize(directory, args.repetitions)
    print(json.dumps(report["median_paired_ratios"], indent=2), flush=True)


if __name__ == "__main__":
    main()
