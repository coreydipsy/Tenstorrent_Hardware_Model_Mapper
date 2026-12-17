#!/usr/bin/env python3
"""Run a resume-safe, randomized three-candidate local-cost pilot."""

import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.activation_residency.synthetic_hardware import idle_lock


PYTHON = Path("python3")
CANDIDATES = (
    "r_dram__a_dram__m_dram",
    "r_dram__a_l1__m_dram",
    "r_dram__a_l1_qkv_l1__m_dram",
)
WEIGHT_PLACEMENTS = {
    "attention": {"intermediate_axis": None, "model_axis": 1},
    "mlp": {"intermediate_axis": 1, "model_axis": None},
}
TIMING = re.compile(
    r"Average speed:\s*([\d.]+)ms @\s*([\d.]+) tok/s/user \(([\d.]+) tok/s throughput\)"
)
PROMPT_LENGTH = re.compile(r"prompt tokens min=(\d+), max=(\d+)")


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def source_hashes(manifest):
    return {
        relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        for relative in manifest["source_sha256"]
    }


def randomized_blocks(seed, repetitions):
    randomizer = random.Random(seed)
    blocks = []
    for repetition in range(1, repetitions + 1):
        order = list(CANDIDATES)
        randomizer.shuffle(order)
        blocks.append({"repetition": repetition, "candidate_order": order})
    return blocks


def make_command(prompt, target):
    demo = ROOT / "models/tt_transformers/demo/simple_text_demo_auto_shard.py"
    wrapper = ROOT / "experiments/placement_throughput/joint_plan_benchmark.py"
    return [
        str(PYTHON),
        str(wrapper),
        str(demo),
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
        "4096",
        "--max_generated_tokens",
        "128",
        "--data_parallel",
        "1",
        "--repeat_batches",
        "1",
        "--stop_at_eos",
        "0",
        "--enable_trace",
        f"--input_prompts={prompt}",
        "--instruct",
        "0",
        "--mode",
        "full",
        "--page_params",
        '{"page_block_size":64,"page_max_num_blocks_per_dp":64}',
    ]


def run_environment(checkpoint, output, target, predictions, *, model="Qwen2.5-1.5B", mesh=(1, 4)):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("AUTO_SHARD_", "FORCE_", "MLP_FF", "ATTN_")) or key in (
            "CI",
            "PYTEST_ADDOPTS",
            "AUTO_DP",
            "PAD_MLP_CORES",
            "MAX_PREFILL_CHUNK_SIZE",
            "TT_MESH_GRAPH_DESC_PATH",
            "TT_CACHE_PATH",
            "TT_METAL_CACHE",
        ):
            env.pop(key, None)
    env.update(
        HF_MODEL=str(checkpoint),
        HF_HOME="~/.cache/huggingface",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        PYTHONPATH=str(ROOT),
        MESH_DEVICE="AUTO",
        FORCE_MESH=f"{mesh[0]}x{mesh[1]}",
        AUTO_DP="0",
        ARCH_NAME="wormhole_b0",
        AUTO_SHARD_OBJECTIVE="analytical",
        AUTO_SHARD_OPTIMIZED="0",
        AUTO_SHARD_JOINT_SELECTION="1",
        AUTO_SHARD_ALLOW_EXPERIMENTAL_QUALITY="1",
        FORCE_HOST_SAMPLING="1",
        TT_METAL_HOME="/opt/tt-metal",
        TT_METAL_RUNTIME_ROOT="/opt/tt-metal",
        # Keep compiled tensors isolated per source-stamped study as well as
        # per model and mesh. The runtime aliases 1x4 and 2x2 as N150x4.
        TT_CACHE_PATH=(
            f"~/.cache/tt-placement-cost/{output.name}/{model}/{mesh[0]}x{mesh[1]}"
        ),
        TT_METAL_CACHE="~/.cache/tt-metal-placement-cost",
        PINNED_DEVICE_IDS="[0,1,2,3]",
        JOINT_BENCHMARK_TARGET=str(target),
        JOINT_BENCHMARK_PREDICTIONS=str(predictions),
    )
    return env


def validate_run(row, output, prompt, target):
    log = ROOT / row["log"]
    text = log.read_text(errors="replace")
    timing = TIMING.findall(text)
    lengths = PROMPT_LENGTH.findall(text)
    prediction_path = output / row["predictions"]
    if (
        row["exit_code"] != 0
        or not re.search(r"\b1 passed\b", text)
        or len(timing) != 1
        or lengths != [("256", "256")]
        or not prediction_path.is_file()
    ):
        return False
    predicted = json.loads(prediction_path.read_text())
    selected = [item for item in predicted if item["selected_for_run"]]
    if (
        len(selected) != 1
        or selected[0]["local_candidate"] != row["candidate"]
        or selected[0]["mesh"] != [1, 4]
        or selected[0]["dp"] != 1
        or selected[0]["attention_weight_placement"] != WEIGHT_PLACEMENTS["attention"]
        or selected[0]["mlp_weight_placement"] != WEIGHT_PLACEMENTS["mlp"]
    ):
        return False
    tpot, user, total = map(float, timing[0])
    row.update(
        status="passed",
        tpot_ms=tpot,
        tokens_per_second_user=user,
        tokens_per_second_total=total,
        selected_prediction=selected[0],
        log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
        predictions_sha256=hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
    )
    return True


def _percentile(values, probability):
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _median_ci(values, seed):
    randomizer = random.Random(seed)
    medians = []
    for _ in range(10_000):
        sample = sorted(randomizer.choice(values) for _ in values)
        medians.append(sample[len(sample) // 2])
    return [_percentile(medians, 0.025), _percentile(medians, 0.975)]


def _paired_bootstrap(samples, statistic, seed):
    randomizer = random.Random(seed)
    values = []
    for _ in range(10_000):
        indexes = [randomizer.randrange(len(samples)) for _ in samples]
        values.append(statistic(indexes))
    return [_percentile(values, 0.025), _percentile(values, 0.975)]


def summarize(results, predictions, *, mesh=(1, 4), attention=None, mlp=None):
    repetitions = max(row["repetition"] for row in results)
    if {row["repetition"] for row in results} != set(range(1, repetitions + 1)):
        raise ValueError("Pilot results must contain every repetition from 1 through the maximum")
    attention = WEIGHT_PLACEMENTS["attention"] if attention is None else attention
    mlp = WEIGHT_PLACEMENTS["mlp"] if mlp is None else mlp
    ranked = [
        row
        for row in predictions
        if row["mesh"] == list(mesh)
        and row["dp"] == 1
        and row["attention_weight_placement"] == attention
        and row["mlp_weight_placement"] == mlp
        and row["local_candidate"] in CANDIDATES
    ]
    if len(ranked) != len(CANDIDATES):
        raise ValueError(f"Expected {len(CANDIDATES)} matched predictions, found {len(ranked)}")
    predicted = {row["local_candidate"]: row for row in ranked}
    selector = min(CANDIDATES, key=lambda name: predicted[name]["predicted_tpot_ms_over_127_timed_iterations"])
    measured = {(row["repetition"], row["candidate"]): row["tpot_ms"] for row in results}
    summary = {
        "selector_choice": selector,
        "predicted_tpot_ms": {
            name: predicted[name]["predicted_tpot_ms_over_127_timed_iterations"] for name in CANDIDATES
        },
        "measured": {},
        "paired_local_delta_ms_vs_dram": {},
        "per_repetition_regret": [],
    }
    for index, name in enumerate(CANDIDATES):
        values = [measured[(rep, name)] for rep in range(1, repetitions + 1)]
        median = sorted(values)[repetitions // 2]
        summary["measured"][name] = {
            "values_ms": values,
            "median_ms": median,
            "min_ms": min(values),
            "max_ms": max(values),
            "median_bootstrap_95pct_ci_ms": _median_ci(values, 20261130 + index),
            "prediction_error_ms": median
            - predicted[name]["predicted_tpot_ms_over_127_timed_iterations"],
            "absolute_prediction_error_ms": abs(
                median - predicted[name]["predicted_tpot_ms_over_127_timed_iterations"]
            ),
        }
        deltas = [
            measured[(rep, name)] - measured[(rep, CANDIDATES[0])]
            for rep in range(1, repetitions + 1)
        ]
        summary["paired_local_delta_ms_vs_dram"][name] = {
            "values_ms": deltas,
            "median_ms": sorted(deltas)[repetitions // 2],
            "predicted_ms": predicted[name]["predicted_tpot_ms_over_127_timed_iterations"]
            - predicted[CANDIDATES[0]]["predicted_tpot_ms_over_127_timed_iterations"],
            "median_fraction_of_dram_tpot": sorted(deltas)[repetitions // 2]
            / summary["measured"][CANDIDATES[0]]["median_ms"],
            "paired_bootstrap_95pct_ci_ms": _paired_bootstrap(
                deltas, lambda indexes: sorted(deltas[index] for index in indexes)[len(indexes) // 2],
                20261140 + index,
            ),
        }
    for rep in range(1, repetitions + 1):
        winner = min(measured[(rep, name)] for name in CANDIDATES)
        chosen = measured[(rep, selector)]
        summary["per_repetition_regret"].append(
            {"repetition": rep, "best_ms": winner, "selector_ms": chosen, "regret": (chosen - winner) / winner}
        )
    best_name = min(CANDIDATES, key=lambda name: summary["measured"][name]["median_ms"])
    best = summary["measured"][best_name]["median_ms"]
    selected = summary["measured"][selector]["median_ms"]
    summary["measured_best_candidate"] = best_name
    summary["median_regret"] = (selected - best) / best
    selector_best_deltas = [
        measured[(rep, selector)] - measured[(rep, best_name)]
        for rep in range(1, repetitions + 1)
    ]
    summary["selector_vs_measured_best_delta_ms"] = {
        "values_ms": selector_best_deltas,
        "median_ms": sorted(selector_best_deltas)[repetitions // 2],
        "paired_bootstrap_95pct_ci_ms": _paired_bootstrap(
            selector_best_deltas,
            lambda indexes: sorted(selector_best_deltas[index] for index in indexes)[len(indexes) // 2],
            20261155,
        ),
    }
    regret_samples = [
        {
            name: [measured[(rep, name)] for rep in range(1, repetitions + 1)]
            for name in CANDIDATES
        }
    ]

    def paired_regret(indexes):
        medians = {
            name: sorted(regret_samples[0][name][index] for index in indexes)[len(indexes) // 2]
            for name in CANDIDATES
        }
        best_value = min(medians.values())
        return (medians[selector] - best_value) / best_value

    summary["paired_bootstrap_regret_95pct_ci"] = _paired_bootstrap(
        list(range(repetitions)), paired_regret, 20261150
    )
    predicted_ranks = {
        name: sorted(CANDIDATES, key=lambda item: predicted[item]["predicted_tpot_ms_over_127_timed_iterations"]).index(name)
        for name in CANDIDATES
    }
    measured_ranks = {
        name: sorted(CANDIDATES, key=lambda item: summary["measured"][item]["median_ms"]).index(name)
        for name in CANDIDATES
    }
    rank_square_error = sum((predicted_ranks[name] - measured_ranks[name]) ** 2 for name in CANDIDATES)
    summary["rank_correlation_spearman"] = 1 - 6 * rank_square_error / (
        len(CANDIDATES) * (len(CANDIDATES) ** 2 - 1)
    )
    summary["top_ranked_candidate_agreement"] = selector == best_name
    winner_ci = summary["measured"][best_name]["median_bootstrap_95pct_ci_ms"]
    winner_uncertain = any(
        max(winner_ci[0], summary["measured"][name]["median_bootstrap_95pct_ci_ms"][0])
        <= min(winner_ci[1], summary["measured"][name]["median_bootstrap_95pct_ci_ms"][1])
        for name in CANDIDATES
        if name != best_name
    )
    selector_best_delta_ci = summary["selector_vs_measured_best_delta_ms"]["paired_bootstrap_95pct_ci_ms"]
    selector_separated_from_measured_best = selector_best_delta_ci[0] > 0 or selector_best_delta_ci[1] < 0
    summary["measured_winner_uncertain"] = winner_uncertain
    summary["selector_separated_from_measured_best"] = selector_separated_from_measured_best
    if best_name == selector and not winner_uncertain:
        summary["decision_label"] = "clear_pass"
    elif summary["median_regret"] <= 0.03:
        summary["decision_label"] = "accepted_close"
    elif summary["median_regret"] > 0.03 and selector_separated_from_measured_best:
        summary["decision_label"] = "clear_miss"
    else:
        summary["decision_label"] = "uncertain"
    summary["scope_limit"] = "One model/mesh and one calibration prompt length; pilot evidence only."
    return summary


def run(output, repetitions=3, seed=20261130, max_heartbeat_retries=2):
    output = Path(output).resolve()
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["source_sha256"] != source_hashes(manifest):
        raise RuntimeError("Execution source changed since the DRAM baseline; stop before hardware")
    if manifest["prompt_tokens"] != [256] or manifest["decode_iterations"] != 128:
        raise ValueError("This pilot runner is fixed to a 256-token prompt and 128 decode iterations")
    if manifest["mesh"] != [1, 4] or manifest["dp"] != 1:
        raise ValueError("This pilot runner is fixed to Qwen2.5-1.5B TP4 on a 1x4 mesh")
    prompt = ROOT / manifest["prompt"]
    checkpoint = Path(manifest["checkpoint"])
    blocks = randomized_blocks(seed, repetitions)
    runner_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    save(output / "pilot-order-v2.json", {
        "seed": seed, "blocks": blocks, "runner_sha256": runner_sha, "source_commit": manifest["source_commit"]
    })
    status_path = output / "pilot-status-v2.json"
    result_path = output / "pilot-results-v2.json"
    results = json.loads(result_path.read_text())["runs"] if result_path.exists() else []
    completed = {row["run_id"] for row in results if row.get("status") == "passed"}
    save(status_path, {"stage": "paired_pilot", "status": "running", "completed_runs": len(results)})
    for block in blocks:
        repetition = block["repetition"]
        for candidate in block["candidate_order"]:
            run_id = f"v2-rep{repetition:02d}-{candidate}"
            if run_id in completed:
                continue
            target = output / f"{candidate}.target.json"
            prediction_path = output / f"{run_id}.predictions.json"
            row = {
                "run_id": run_id,
                "candidate": candidate,
                "repetition": repetition,
                "status": "running",
                "target": str(target.relative_to(ROOT)),
                "predictions": str(prediction_path.relative_to(output)),
            }
            save(status_path, {"stage": "paired_pilot", "status": "running", "current_run": run_id,
                               "completed_runs": len(results)})
            env = run_environment(checkpoint, output, target, prediction_path)
            command = make_command(prompt, target)
            for attempt in range(max_heartbeat_retries + 1):
                log = output / f"{run_id}-attempt{attempt + 1}.log"
                row["log"] = str(log.relative_to(ROOT))
                lock = idle_lock()
                started = time.monotonic()
                try:
                    with log.open("x") as stream:
                        process = subprocess.run(
                            command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=2100
                        )
                finally:
                    lock.close()
                row.update(exit_code=process.returncode, elapsed_seconds=time.monotonic() - started)
                if validate_run(row, output, prompt, target):
                    break
                text = log.read_text(errors="replace")
                heartbeat = (
                    "ETH core heartbeat check failed" in text
                    and "Timed out waiting for ETH heartbeat" in text
                )
                if not heartbeat or attempt == max_heartbeat_retries:
                    row.update(status="failed", reason="heartbeat retries exhausted" if heartbeat else "run validation failed")
                    break
                row["status"] = "retrying"
            results.append(row)
            save(result_path, {"status": "running", "runs": results})
            save(status_path, {"stage": "paired_pilot", "status": row["status"], "last_run": run_id,
                               "completed_runs": len(results)})
            print(json.dumps(row), flush=True)
            if row["status"] != "passed":
                raise RuntimeError(f"Pilot stopped at {run_id}; inspect {row.get('log')}")
            completed.add(run_id)
    if len(results) != repetitions * len(CANDIDATES):
        raise RuntimeError(f"Expected {repetitions * len(CANDIDATES)} passed runs, found {len(results)}")
    predictions = json.loads((output / "predictions-256.json").read_text())
    summary = summarize(results, predictions)
    save(output / "pilot-summary-v2.json", summary)
    save(result_path, {"status": "passed", "runs": results, "summary": "pilot-summary-v2.json"})
    save(status_path, {"stage": "paired_pilot", "status": "passed", "completed_runs": len(results),
                       "summary": "pilot-summary-v2.json"})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--max-heartbeat-retries", type=int, default=2)
    args = parser.parse_args()
    if args.repetitions < 3 or args.repetitions % 2 == 0 or args.max_heartbeat_retries < 0:
        parser.error("The pilot requires an odd number of at least three paired repetitions and nonnegative retries")
    run(args.directory, args.repetitions, args.seed, args.max_heartbeat_retries)
