#!/usr/bin/env python3
"""Run eager + trace numerical validation for key Llama-3.1-8B joint-search plans."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.placement_throughput import block_placement_python
from models.tt_transformers.tt.auto_shard.cost_model import block_execution as model

PYTHON = "python3"
WORKER = ROOT / "experiments/placement_throughput/joint_correctness_worker.py"
PROMPT = ROOT / "experiments/placement_throughput/block_hardware_results/llama31-1x4-27way-20261207-postreset-v2/prompts/128.json"
CHECKPOINT = Path("/path/to/models/Llama-3.1-8B-Instruct")
OUT_DIR = ROOT / "experiments/placement_throughput/results/llama31-joint-search-20261208/numerical-validation"

CASES = [
    {
        "slug": "1x4-attn1_null-mlp1_null",
        "mesh": [1, 4],
        "device_ids": [0, 1, 2, 3],
        "attention": {"intermediate_axis": 1, "model_axis": None},
        "mlp": {"intermediate_axis": 1, "model_axis": None},
        "policies": ["r_dram__a_dram__m_dram", "r_l1__a_dram__m_l1"],
    },
    {
        "slug": "1x4-attn1_null-mlpnull_1",
        "mesh": [1, 4],
        "device_ids": [0, 1, 2, 3],
        "attention": {"intermediate_axis": 1, "model_axis": None},
        "mlp": {"intermediate_axis": None, "model_axis": 1},
        "policies": ["r_dram__a_dram__m_dram", "r_l1__a_dram__m_auto"],
    },
    {
        "slug": "1x2-attn1_null-mlp1_null",
        "mesh": [1, 2],
        "device_ids": [0, 1, 2, 3],
        "attention": {"intermediate_axis": 1, "model_axis": None},
        "mlp": {"intermediate_axis": 1, "model_axis": None},
        "policies": ["r_dram__a_dram__m_dram", "r_l1__a_dram__m_l1"],
    },
]


def run_worker(
    *,
    case: dict,
    policy: str,
    mode: str,
    run_dir: Path,
    tensor_output: Path,
    baseline: Path | None = None,
    eager_reference: Path | None = None,
) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"
    if result_path.exists():
        existing = json.loads(result_path.read_text())
        if existing.get("status") == "passed":
            return existing

    target = {
        "mesh": case["mesh"],
        "dp": 1,
        "attention": case["attention"],
        "mlp": case["mlp"],
        "local": policy,
    }
    target_path = run_dir / "target.json"
    target_path.write_text(json.dumps(target, indent=2) + "\n")

    spec = {
        "mode": mode,
        "seed": 20261208,
        "device": case["device_ids"][0],
        "device_ids": case["device_ids"],
        "mesh_shape": case["mesh"],
        "prompt": str(PROMPT),
        "prompt_sha256": model.file_sha(PROMPT),
        "prompt_length": 128,
        "max_seq_len": 1024,
        "manual_capability_study": True,
        "tensor_output": str(tensor_output),
        "baseline": str(baseline) if baseline else None,
        "baseline_sha256": model.file_sha(baseline) if baseline else None,
        "eager_reference": str(eager_reference) if eager_reference else None,
        "eager_reference_sha256": model.file_sha(eager_reference) if eager_reference else None,
    }
    spec_path = run_dir / "spec.json"
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")

    env = os.environ.copy()
    env.pop("LLAMA_DIR", None)
    env.update(
        {
            "BLOCK_STUDY_SPEC": str(spec_path),
            "BLOCK_STUDY_RESULT": str(result_path),
            "JOINT_BENCHMARK_TARGET": str(target_path),
            "HF_MODEL": str(CHECKPOINT),
            "TT_METAL_RUNTIME_ROOT": "/opt/tt-metal",
            "PATH": "/opt/tt-metal/runtime/sfpi/compiler/bin:" + env.get("PATH", ""),
            "AUTOSHARD_LOCAL_POLICY": policy,
            "AUTOSHARD_FORCE_ANALYTICAL": "1",
        }
    )

    argv = [
        PYTHON,
        str(WORKER),
        "-m",
        "pytest",
        "models/tt_transformers/demo/simple_text_demo_auto_shard.py",
        "-k",
        "performance and batch-1 and not ci",
        "-q",
        "-s",
        "-c",
        str(ROOT / "pytest.ini"),
        f"--rootdir={ROOT}",
        f"--confcutdir={ROOT}",
        "--color=no",
        "--timeout=1800",
        "--batch_size",
        "1",
        "--max_seq_len",
        "1024",
        "--max_generated_tokens",
        "128",
        "--data_parallel",
        "1",
        "--repeat_batches",
        "1",
        "--stop_at_eos",
        "0",
        "--enable_trace",
        f"--input_prompts={PROMPT}",
        "--instruct",
        "0",
        "--mode",
        "full",
        "--page_params",
        json.dumps(dict(page_block_size=64, page_max_num_blocks_per_dp=16)),
    ]
    log_path = run_dir / "worker.log"
    print(f"START {case['slug']} {policy} {mode}", flush=True)
    proc = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True)
    log_path.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr)
    if proc.returncode != 0 or not result_path.exists():
        raise RuntimeError(f"Failed {case['slug']} {policy} {mode} (rc={proc.returncode}); see {log_path}")
    res = json.loads(result_path.read_text())
    print(f"FINISH {case['slug']} {policy} {mode} -> {res.get('status')}", flush=True)
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for case in CASES:
        slug = case["slug"]
        case_dir = OUT_DIR / slug
        ddd_eager_pt = case_dir / "ddd-eager.pt"
        ddd_eager = run_worker(
            case=case,
            policy="r_dram__a_dram__m_dram",
            mode="eager",
            run_dir=case_dir / "ddd-eager",
            tensor_output=ddd_eager_pt,
        )
        ddd_trace_pt = case_dir / "ddd-trace.pt"
        ddd_trace = run_worker(
            case=case,
            policy="r_dram__a_dram__m_dram",
            mode="trace",
            run_dir=case_dir / "ddd-trace",
            tensor_output=ddd_trace_pt,
            baseline=ddd_eager_pt,
            eager_reference=ddd_eager_pt,
        )
        summary[slug] = {
            "r_dram__a_dram__m_dram": {
                "eager_status": ddd_eager.get("status"),
                "trace_status": ddd_trace.get("status"),
                "trace_correctness": ddd_trace.get("trace_correctness"),
            }
        }
        for policy in case["policies"]:
            if policy == "r_dram__a_dram__m_dram":
                continue
            pol_eager_pt = case_dir / f"{policy}-eager.pt"
            pol_eager = run_worker(
                case=case,
                policy=policy,
                mode="eager",
                run_dir=case_dir / f"{policy}-eager",
                tensor_output=pol_eager_pt,
                baseline=ddd_eager_pt,
            )
            pol_trace_pt = case_dir / f"{policy}-trace.pt"
            pol_trace = run_worker(
                case=case,
                policy=policy,
                mode="trace",
                run_dir=case_dir / f"{policy}-trace",
                tensor_output=pol_trace_pt,
                baseline=ddd_eager_pt,
                eager_reference=pol_eager_pt,
            )
            summary[slug][policy] = {
                "eager_status": pol_eager.get("status"),
                "baseline_metrics": pol_eager.get("baseline_metrics"),
                "trace_status": pol_trace.get("status"),
                "trace_correctness": pol_trace.get("trace_correctness"),
            }
    out_summary = OUT_DIR / "summary.json"
    out_summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_summary}")


if __name__ == "__main__":
    main()
