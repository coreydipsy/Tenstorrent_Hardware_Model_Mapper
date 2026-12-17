#!/usr/bin/env python3
"""Resume the prioritized Llama 3.1 joint-search comparison queue."""
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/placement_throughput/results/llama31-joint-search-20261208"
CSV_PATH = OUT / "results.csv"
STATE = OUT / "queue-state.json"
PROMPT = ROOT / "experiments/placement_throughput/block_hardware_results/llama31-1x4-27way-20261207-postreset-v2/prompts/128.json"
CHECKPOINT = Path("/path/to/models/Llama-3.1-8B-Instruct")
RUNNER = ROOT / "experiments/placement_throughput/run_residency_repetitions.py"
PYTHON = Path("python3")
AVG_RE = re.compile(r"Average speed:\s*([0-9.]+)ms")
ORDER = {"1x2": 0, "2x2": 1, "1x4": 2, "1x1": 3}


def load_rows():
    with CSV_PATH.open() as f:
        return list(csv.DictReader(f))


def save_rows(rows):
    fields = list(rows[0])
    tmp = CSV_PATH.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    tmp.replace(CSV_PATH)


def render():
    subprocess.run([sys.executable, str(ROOT / "experiments/placement_throughput/render_llama31_joint_search.py")], check=True)


def parse_timing(log_path):
    if not log_path.exists():
        return None
    found = AVG_RE.findall(log_path.read_text(errors="replace"))
    return float(found[-1]) if found else None


def write_state(state):
    tmp = STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    tmp.replace(STATE)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pred = json.loads((OUT / "frozen-predictions.json").read_text())
    state = json.loads(STATE.read_text()) if STATE.exists() else {
        "schema": "llama31_joint_queue_v1", "status": "running",
        "prediction_sha256": __import__("hashlib").sha256((OUT / "frozen-predictions.json").read_bytes()).hexdigest(),
        "started_unix": time.time(), "jobs": [],
    }
    state["status"] = "running"
    rows = load_rows()
    ordered = sorted(rows, key=lambda r: (ORDER[r["mesh"]], r["attention_axes"], r["mlp_axes"]))
    for row in ordered:
        local = row["predicted_best_local"]
        todo = []
        if not row["measured_ddd_ms"]:
            todo.append("r_dram__a_dram__m_dram")
        if not row["measured_selected_ms"]:
            if local != "r_dram__a_dram__m_dram" and local not in todo:
                todo.append(local)
            elif local == "r_dram__a_dram__m_dram" and "r_dram__a_dram__m_dram" not in todo:
                todo.append(local)
        if not todo:
            continue
        mesh = row["mesh"]
        attn = json.loads(row["attention_axes"])
        mlp = json.loads(row["mlp_axes"])
        tag = f"{mesh}-attn{attn[0]}-{attn[1]}-mlp{mlp[0]}-{mlp[1]}"
        candidate_tag = "-".join("DDD" if c == "r_dram__a_dram__m_dram" else c for c in todo)
        output = OUT / "runs" / f"{tag}-todo-{candidate_tag}"
        command = [str(PYTHON), str(RUNNER), "--checkpoint", str(CHECKPOINT), "--prompt", str(PROMPT),
                   "--output", str(output), "--model", "Llama-3.1-8B", "--mesh", mesh,
                   "--attention", json.dumps({"intermediate_axis": attn[0], "model_axis": attn[1]}),
                   "--mlp", json.dumps({"intermediate_axis": mlp[0], "model_axis": mlp[1]}),
                   "--candidates", ",".join(todo), "--repetitions", "1", "--seed", "20261208",
                   "--max-seq-len", "1024", "--decode-steps", "128", "--heartbeat-retries", "2",
                   "--continue-on-failure"]
        job = {"id": tag, "mesh": mesh, "attention_axes": attn, "mlp_axes": mlp,
               "candidates": todo, "status": "running", "command": command,
               "started_unix": time.time(), "output": str(output.relative_to(ROOT))}
        state["jobs"].append(job); write_state(state)
        env = os.environ.copy()
        env["RESIDENCY_RECORD_PROGRAM_OBSERVATIONS"] = "1"
        log_path = output / "outer-queue.log"
        output.mkdir(parents=True, exist_ok=True)
        with log_path.open("w") as log:
            proc = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        results_path = output / "results.json"
        runs = json.loads(results_path.read_text()).get("runs", []) if results_path.exists() else []
        values = {r["candidate"]: parse_timing(ROOT / r["log"]) for r in runs if r.get("status") == "passed"}
        rows = load_rows()
        live = next(r for r in rows if r["mesh"] == mesh and r["attention_axes"] == json.dumps(attn, separators=(",", ":"))
                    and r["mlp_axes"] == json.dumps(mlp, separators=(",", ":")))
        for candidate, value in values.items():
            if value is None:
                continue
            arr_key = "ddd_repetitions_ms" if candidate == "r_dram__a_dram__m_dram" else "selected_repetitions_ms"
            med_key = "measured_ddd_ms" if candidate == "r_dram__a_dram__m_dram" else "measured_selected_ms"
            prior = live[arr_key]
            live[arr_key] = f"{prior};{value:.3f}".strip(";") if prior else f"{value:.3f}"
            vals = [float(x) for x in live[arr_key].split(";") if x]
            live[med_key] = f"{sorted(vals)[len(vals)//2]:.3f}"
            if candidate == local == "r_dram__a_dram__m_dram":
                live["selected_repetitions_ms"] = live[arr_key]
                live["measured_selected_ms"] = live[med_key]
            if candidate == local:
                live["numerical_status"] = "not measured by performance runner"
            source = f"{output.relative_to(ROOT)}; exact policy run passed"
            live["measurement_source"] = (live["measurement_source"] + "; " + source).strip("; ")
        if live["measured_ddd_ms"] and live["measured_selected_ms"]:
            d, s = float(live["measured_ddd_ms"]), float(live["measured_selected_ms"])
            live["improvement_pct"] = f"{100*(d-s)/d:.3f}"
            live["status"] = "both DDD and selected timing available; numerical admission separate"
        else:
            live["status"] = "partial timing coverage; see queue state"
        save_rows(rows)
        job.update(status="complete" if proc.returncode == 0 else "completed_with_failures",
                   exit_code=proc.returncode, finished_unix=time.time(),
                   candidate_results=runs, log=str(log_path.relative_to(ROOT)))
        write_state(state); render()
        print(json.dumps({"job": tag, "status": job["status"], "measured": values}), flush=True)
    state["status"] = "complete" if all(r["measured_ddd_ms"] and r["measured_selected_ms"] for r in load_rows()) else "partial"
    state["finished_unix"] = time.time()
    write_state(state); render()


if __name__ == "__main__":
    main()
