#!/usr/bin/env python3
"""Two-stage blind replay & complete multi-mesh evaluation for the unified D/I/S model.

Stage 1 (``predict``) reads ONLY pre-execution specifications (model dimensions,
workload, mesh topology, weight sharding, tensor dtypes, and hardware parameters)
and freezes complete predictions to ``unified-dis-predictions-20261208.json``:
  1. All 15 fixed-mesh D/I studies (7 calibration + 7 held-out + 1 partial)
  2. Strict-eligible 1x1 D/I + Residual-S 12/8-way cohort across all 5 paper models
  3. Dispatch-latency & L1-bandwidth sensitivity sweeps (unfitted parameter check)
  4. Complete multi-mesh plans via joint_selection.rank_complete_plans across models
     having multi-mesh hardware measurements (Original vs Sequential vs Joint).

Stage 2 (``evaluate``) compares the sealed predictions against strict-admitted,
source-matched hardware archives without mutating any predictions or parameters.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.tt_transformers.tt.auto_shard.cost_model import (  # noqa: E402
    block_execution,
    joint_selection as joint,
    local_analytical,
    mesh_selection as mesh,
    sharding,
)
from models.tt_transformers.tt.auto_shard.cost_model.workload import (  # noqa: E402
    AttentionLayer,
    SequenceWorkload,
    Workload,
)
from models.tt_transformers.tt.auto_shard.local_layout import (  # noqa: E402
    select_residual_core_grid,
)


AVG_SPEED_RE = re.compile(r"Average speed:\s*([0-9.]+)ms")
MEM_END_RE = re.compile(r'"end":\{"x":(\d+),"y":(\d+)\}')

DI_NAMES = tuple(
    f"r_{r}__a_{a}__m_{m}"
    for r in ("dram", "l1")
    for a in ("dram", "l1")
    for m in ("dram", "l1")
)
DI_PLUS_RES_S_NAMES = DI_NAMES + tuple(
    f"r_auto__a_{a}__m_{m}" for a in ("dram", "l1") for m in ("dram", "l1")
)
SHORT_CODE = {
    "r_dram__a_dram__m_dram": "DDD",
    "r_dram__a_dram__m_l1": "DDI",
    "r_dram__a_l1__m_dram": "DID",
    "r_dram__a_l1__m_l1": "DII",
    "r_l1__a_dram__m_dram": "IDD",
    "r_l1__a_dram__m_l1": "IDI",
    "r_l1__a_l1__m_dram": "IID",
    "r_l1__a_l1__m_l1": "III",
    "r_auto__a_dram__m_dram": "SDD",
    "r_auto__a_dram__m_l1": "SDI",
    "r_auto__a_l1__m_dram": "SID",
    "r_auto__a_l1__m_l1": "SII",
}

DEFAULT_PRED_PATH = REPO_ROOT / "docs/data-placement/results/unified-dis-predictions-20261208.json"
DEFAULT_EVAL_JSON = REPO_ROOT / "docs/data-placement/results/unified-dis-evaluation-20261208.json"
DEFAULT_EVAL_MD = REPO_ROOT / "docs/data-placement/results/unified-dis-evaluation-20261208.md"
DEFAULT_SINGLE_CHIP_EVAL = REPO_ROOT / "docs/data-placement/results/unified-27way-single-chip-evaluation-20261208.json"
DEFAULT_SINGLE_CHIP_PRED = REPO_ROOT / "docs/data-placement/results/unified-27way-single-chip-predictions-20261208.json"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_current_single_chip_s(path: Path | None, manifest: dict) -> tuple[dict, dict | None]:
    """Load only source-matched, exact-mapping S rows from the single-chip join."""
    if path is None:
        return {}, None
    evaluation = json.loads(path.read_text())
    frozen_path = REPO_ROOT / evaluation["frozen_prediction_file"]
    if _file_sha256(frozen_path) != evaluation.get("frozen_prediction_sha256"):
        raise ValueError("single-chip evaluation does not match its frozen prediction manifest")
    single_predictions = json.loads(frozen_path.read_text())
    joint_sources = manifest["frozen_model"]
    source_pairs = (
        ("local_analytical_sha256", "models/tt_transformers/tt/auto_shard/cost_model/local_analytical.py"),
        ("joint_selection_sha256", "models/tt_transformers/tt/auto_shard/cost_model/joint_selection.py"),
        ("width_shard_cost_sha256", "models/tt_transformers/tt/auto_shard/width_shard_cost.py"),
    )
    for joint_key, single_key in source_pairs:
        if joint_sources.get(joint_key) != single_predictions.get("source_sha256", {}).get(single_key):
            raise ValueError(f"frozen joint/single-chip cost source mismatch: {joint_key}")

    overlays: dict[str, dict[str, dict]] = {}
    required_prompts = tuple(str(v) for v in evaluation.get("prompt_lengths", (128, 2048)))
    expected_names = set(single_predictions.get("candidate_names", ()))
    for model_name, model_row in evaluation.get("models", {}).items():
        current: dict[str, dict] = {}
        for candidate in sorted(expected_names):
            if "auto" not in candidate:
                continue
            sample_values: list[float] = []
            numerical_by_prompt = {}
            rows = model_row.get("workloads", {})
            eligible = True
            for prompt in required_prompts:
                row = rows.get(prompt, {}).get(candidate)
                source_matches = row.get("source_hash_match", {}) if row else {}
                if not (
                    row
                    and row.get("performance_eligible")
                    and row.get("actual_mapping_match")
                    and row.get("timing_run_config_identity_match")
                    and row.get("timing_sample_count", 0) >= 3
                    and source_matches
                    and all(source_matches.values())
                ):
                    eligible = False
                    break
                samples = [float(v) for v in row.get("timing_samples_ms", [])]
                if len(samples) < 3:
                    eligible = False
                    break
                sample_values.extend(samples)
                numerical_by_prompt[prompt] = {
                    "strict_passed": row.get("strict_numerical_passed"),
                    "strict_admission": row.get("numerical_strict_admission"),
                }
            if not eligible or not sample_values:
                continue
            current[candidate] = {
                "median_ms": statistics.median(sample_values),
                "stdev_ms": statistics.stdev(sample_values) if len(sample_values) > 1 else 0.0,
                "min_ms": min(sample_values),
                "max_ms": max(sample_values),
                "n": len(sample_values),
                "source": "source-matched single-chip evaluation; 1x1 local policy",
                "numerical_by_prompt": numerical_by_prompt,
            }
        overlays[model_name] = current
    metadata = {
        "evaluation_file": str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path),
        "frozen_prediction_sha256": evaluation["frozen_prediction_sha256"],
        "shared_cost_sources_match": True,
        "eligible_s_policy_counts": {model: len(rows) for model, rows in overlays.items()},
        "scope": "current shape-sharded S timings added only for 1x1 with no attention/MLP weight split; D/I archives remain unchanged",
    }
    return overlays, metadata


@dataclass(frozen=True)
class ModelSpec:
    model_name: str
    layers: int
    dim: int
    hidden_dim: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab_size: int
    norm_per_module_residual: bool = False


MODELS = {
    "Qwen2.5-1.5B": ModelSpec("Qwen2.5-1.5B", 28, 1536, 8960, 12, 2, 128, 151936),
    "Llama-3.2-1B": ModelSpec("Llama-3.2-1B", 16, 2048, 8192, 32, 8, 64, 128256),
    "Phi-3.5-mini-instruct": ModelSpec("Phi-3.5-mini-instruct", 32, 3072, 8192, 32, 32, 96, 32064),
    "Qwen2.5-7B": ModelSpec("Qwen2.5-7B", 28, 3584, 18944, 28, 4, 128, 152064),
    "Llama-3.1-8B": ModelSpec("Llama-3.1-8B", 32, 4096, 14336, 32, 8, 128, 128256),
    "Gemma-3-27B": ModelSpec("Gemma-3-27B", 62, 5376, 21504, 32, 16, 128, 262208, True),
}


@dataclass(frozen=True)
class FixedStudySpec:
    study_id: str
    split: str
    model_key: str
    mesh: tuple[int, int]
    attention_placement: tuple[int | None, int | None]
    mlp_placement: tuple[int | None, int | None]
    archive_relpath: str
    archive_kind: str  # "summary" | "repeats"
    reference_candidate: str = "r_dram__a_dram__m_dram"


DI_STUDIES: tuple[FixedStudySpec, ...] = (
    FixedStudySpec(
        "qwen15-1x1", "calibration", "Qwen2.5-1.5B", (1, 1), (None, None), (None, None),
        "experiments/placement_throughput/block_hardware_results/qwen15-1x1-27way-20261207/summary.json",
        "summary",
    ),
    FixedStudySpec(
        "qwen15-1x2", "calibration", "Qwen2.5-1.5B", (1, 2), (1, None), (1, None),
        "experiments/placement_throughput/results/qwen15-1x2-residency-repeats-20261207-v1/results.json",
        "repeats",
    ),
    FixedStudySpec(
        "qwen15-1x4", "calibration", "Qwen2.5-1.5B", (1, 4), (None, 1), (1, None),
        "experiments/placement_throughput/results/qwen15-1x4-residency-repeats-20261207-v1/results.json",
        "repeats",
    ),
    FixedStudySpec(
        "llama32-1x1", "calibration", "Llama-3.2-1B", (1, 1), (None, None), (None, None),
        "experiments/placement_throughput/block_hardware_results/llama32-1x1-27way-20261207/summary.json",
        "summary",
    ),
    FixedStudySpec(
        "llama32-1x4", "calibration", "Llama-3.2-1B", (1, 4), (1, None), (1, None),
        "experiments/placement_throughput/results/llama32-1x4-residency-repeats-20261207-v1/results.json",
        "repeats",
    ),
    FixedStudySpec(
        "phi35-1x1", "calibration", "Phi-3.5-mini-instruct", (1, 1), (None, None), (None, None),
        "experiments/placement_throughput/block_hardware_results/phi35-1x1-27way-20261207/summary.json",
        "summary",
    ),
    FixedStudySpec(
        "phi35-1x4", "calibration", "Phi-3.5-mini-instruct", (1, 4), (1, None), (1, None),
        "experiments/placement_throughput/results/phi35-1x4-residency-repeats-20261207-v1/results.json",
        "repeats",
    ),
    FixedStudySpec(
        "qwen15-2x2", "heldout", "Qwen2.5-1.5B", (2, 2), (0, None), (0, None),
        "experiments/placement_throughput/results/qwen15-2x2-residency-repeats-20261207-v1/results.json",
        "repeats",
    ),
    FixedStudySpec(
        "llama31-1x1", "heldout", "Llama-3.1-8B", (1, 1), (None, None), (None, None),
        "experiments/placement_throughput/block_hardware_results/llama31-1x1-27way-20261207/summary.json",
        "summary",
    ),
    FixedStudySpec(
        "qwen7-1x1", "heldout", "Qwen2.5-7B", (1, 1), (None, None), (None, None),
        "experiments/placement_throughput/block_hardware_results/qwen7-1x1-27way-20261207/summary.json",
        "summary",
    ),
    FixedStudySpec(
        "qwen7-1x4", "heldout", "Qwen2.5-7B", (1, 4), (1, None), (1, None),
        "experiments/placement_throughput/results/qwen7-1x4-residency-repeats-20261207-v2/results.json",
        "repeats",
    ),
    FixedStudySpec(
        "qwen7-2x2", "heldout", "Qwen2.5-7B", (2, 2), (1, None), (1, None),
        "experiments/placement_throughput/results/qwen7-2x2-residency-repeats-20261207-v1/results.json",
        "repeats",
    ),
    FixedStudySpec(
        "gemma3-1x4", "heldout", "Gemma-3-27B", (1, 4), (1, None), (1, None),
        "experiments/placement_throughput/results/gemma3-1x4-residency-repeats-20261207-v4/results.json",
        "repeats",
    ),
    FixedStudySpec(
        "gemma3-2x2", "heldout", "Gemma-3-27B", (2, 2), (0, 1), (1, 0),
        "experiments/placement_throughput/results/gemma3-2x2-residency-repeats-20261206-v2/results.json",
        "repeats",
    ),
    FixedStudySpec(
        "llama31-1x4", "heldout_partial", "Llama-3.1-8B", (1, 4), (1, None), (1, None),
        "experiments/placement_throughput/results/llama31-1x4-residency-repeats-20261207-v3/results.json",
        "repeats",
        reference_candidate="r_l1__a_dram__m_dram",
    ),
)

ONE_BY_ONE_27WAY_STUDIES: tuple[FixedStudySpec, ...] = (
    FixedStudySpec(
        "qwen15-1x1-27way", "calibration", "Qwen2.5-1.5B", (1, 1), (None, None), (None, None),
        "experiments/placement_throughput/block_hardware_results/qwen15-1x1-27way-20261207",
        "summary",
    ),
    FixedStudySpec(
        "llama32-1x1-27way", "calibration", "Llama-3.2-1B", (1, 1), (None, None), (None, None),
        "experiments/placement_throughput/block_hardware_results/llama32-1x1-27way-20261207",
        "summary",
    ),
    FixedStudySpec(
        "phi35-1x1-27way", "calibration", "Phi-3.5-mini-instruct", (1, 1), (None, None), (None, None),
        "experiments/placement_throughput/block_hardware_results/phi35-1x1-27way-20261207",
        "summary",
    ),
    FixedStudySpec(
        "llama31-1x1-27way", "heldout", "Llama-3.1-8B", (1, 1), (None, None), (None, None),
        "experiments/placement_throughput/block_hardware_results/llama31-1x1-27way-20261207",
        "summary",
    ),
    FixedStudySpec(
        "qwen7-1x1-27way", "heldout", "Qwen2.5-7B", (1, 1), (None, None), (None, None),
        "experiments/placement_throughput/block_hardware_results/qwen7-1x1-27way-20261207",
        "summary",
    ),
)

MULTI_MESH_MODELS: dict[str, tuple[str, ...]] = {
    "Qwen2.5-1.5B": ("qwen15-1x1", "qwen15-1x2", "qwen15-1x4", "qwen15-2x2"),
    "Qwen2.5-7B": ("qwen7-1x1", "qwen7-1x4", "qwen7-2x2"),
    "Llama-3.2-1B": ("llama32-1x1", "llama32-1x4"),
    "Phi-3.5-mini-instruct": ("phi35-1x1", "phi35-1x4"),
    "Llama-3.1-8B": ("llama31-1x1", "llama31-1x4"),
    "Gemma-3-27B": ("gemma3-1x4", "gemma3-2x2"),
}


@contextmanager
def _env_vars(**pairs):
    prev = {k: os.environ.get(k) for k in pairs}
    try:
        for k, v in pairs.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def spearman(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0

    def _ranks(vals: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        out = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                out[order[k]] = avg
            i = j + 1
        return out

    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0


def _host_context_for(ms: ModelSpec, mesh_shape: tuple[int, int], workload: Workload):
    from models.tt_transformers.tt.mlp_padding import mlp_padding_cores, padded_mlp_width

    args = type("HostArgs", (), {
        "base_model_name": ms.model_name,
        "dim": ms.dim,
        "hidden_dim": ms.hidden_dim,
        "n_heads": ms.n_heads,
        "n_kv_heads": ms.n_kv_heads,
        "head_dim": ms.head_dim,
        "use_qk_fused": True,
        "rms_norm_add_unit_offset": ms.norm_per_module_residual,
        "auto_shard_workload": workload,
    })()
    options = {
        "max_seq_len": 1024,
        "page_params": {"page_block_size": 64, "page_max_num_blocks_per_dp": 16},
        "enable_trace": True,
        "use_prefetcher": False,
        "use_hf_rope": False,
    }
    padded_hidden = padded_mlp_width(
        ms.hidden_dim,
        mlp_padding_cores(ms.model_name),
        mesh_shape[0] * mesh_shape[1],
    )
    return args, options, padded_hidden


def _model_shapes_for(ms: ModelSpec) -> mesh.ModelShapes:
    qkv_size = (ms.n_heads + 2 * ms.n_kv_heads) * ms.head_dim
    return mesh.ModelShapes(
        sharding.AttentionShapes(ms.n_heads, ms.n_kv_heads, ms.head_dim, ms.dim, qkv_size),
        sharding.MLPShapes(ms.dim, ms.hidden_dim),
        ms.layers,
        ms.vocab_size,
    )


def _decode_workload(ms: ModelSpec, decode_steps: int = 200) -> Workload:
    return Workload(
        (tuple([SequenceWorkload(128, 128, 128)]),),
        decode_steps,
        1,
        (AttentionLayer(),) * ms.layers,
        ((1, 1024),),
    )


def _predict_single_study_candidates(
    spec: FixedStudySpec,
    cand_names: tuple[str, ...],
    registry: dict,
    hw_unfitted: local_analytical.HardwareResources,
    hw_calibrated: local_analytical.HardwareResources,
) -> dict:
    ms = MODELS[spec.model_key]
    attn_p = sharding.Placement(*spec.attention_placement)
    mlp_p = sharding.Placement(*spec.mlp_placement)
    shapes = local_analytical.local_operation_shapes(
        ms.dim,
        ms.hidden_dim,
        ms.n_heads,
        ms.n_kv_heads,
        ms.head_dim,
        ms.layers,
        1,
        mesh=spec.mesh,
        attention=attn_p,
        mlp=mlp_p,
        batch=1,
        norm_per_module_residual=ms.norm_per_module_residual,
    )
    dtypes = local_analytical.TensorDtypeSpec()
    qkv_global = (ms.n_heads + 2 * ms.n_kv_heads) * ms.head_dim
    host_args, _, padded_hidden = _host_context_for(ms, spec.mesh, _decode_workload(ms, 1))
    identity = local_analytical.preopen_identity(host_args, spec.mesh, padded_hidden)

    resolved_res_grid = select_residual_core_grid(
        (1, 1, 32, shapes.residual_in_width),
        "width_sharded",
        tuple(identity["worker_grid"]),
        identity["l1_capacity"],
    )

    out_cands = {}
    for name in cand_names:
        cand = registry[name]
        try:
            resolved = local_analytical.resolve_shape_driven_candidate(cand, identity, attn_p, mlp_p)
        except (ValueError, ZeroDivisionError):
            continue
        s_map = local_analytical.resolved_execution_mapping_for(
            resolved, shapes, dtypes, hw_unfitted
        )
        bd_unf = local_analytical.estimate_local_cost(
            shapes, dtypes, hw_unfitted, resolved.policy, resolved_execution_mapping=s_map
        )
        s_map_cal = local_analytical.resolved_execution_mapping_for(
            resolved, shapes, dtypes, hw_calibrated
        )
        bd_cal = local_analytical.estimate_local_cost(
            shapes, dtypes, hw_calibrated, resolved.policy, resolved_execution_mapping=s_map_cal
        )
        leg_ms = (
            local_analytical.estimate_delta_seconds(
                resolved,
                ms.dim,
                ms.layers,
                1,
                qkv_size=qkv_global,
                attention=attn_p,
                mlp=mlp_p,
                mesh=spec.mesh,
                identity=identity,
            )
            * 1000.0
        )
        out_cands[name] = {
            "short": SHORT_CODE.get(name, name),
            "resolved_residual_grid": (
                list(resolved.policy.residual_core_grid)
                if resolved.policy.residual_layout == "width_sharded"
                else None
            ),
            "unified_delta_ms": bd_unf.total_delta_seconds * 1000.0,
            "calibrated_di_delta_ms": bd_cal.total_delta_seconds * 1000.0,
            "legacy_delta_ms": leg_ms,
            "dram_act_ms_delta": bd_unf.dram_act_seconds_delta * 1000.0,
            "l1_noc_ms_delta": bd_unf.l1_noc_seconds_delta * 1000.0,
            "dispatch_ms_delta": bd_unf.dispatch_seconds_delta * 1000.0,
            "s_delta_ms": (bd_unf.s_compute_seconds_delta + bd_unf.s_noc_seconds_delta) * 1000.0,
        }

    return {
        "split": spec.split,
        "model_key": spec.model_key,
        "mesh": list(spec.mesh),
        "attention_placement": list(spec.attention_placement),
        "mlp_placement": list(spec.mlp_placement),
        "reference_candidate": spec.reference_candidate,
        "expected_residual_s_grid": list(resolved_res_grid),
        "local_operation_shapes": asdict(shapes),
        "candidates": out_cands,
    }


def _predict_sensitivity(registry: dict) -> dict:
    """Pure pre-execution D/I predictions under varied unfitted dispatch / L1 BW."""
    dispatch_grid_us = (0.0, 1.0, 3.0, 6.0)
    l1_bw_grid_gbs = (190.0, 512.0, 1000.0)
    dtypes = local_analytical.TensorDtypeSpec()
    sweeps = {}
    for spec in DI_STUDIES:
        ms = MODELS[spec.model_key]
        attn_p = sharding.Placement(*spec.attention_placement)
        mlp_p = sharding.Placement(*spec.mlp_placement)
        shapes = local_analytical.local_operation_shapes(
            ms.dim, ms.hidden_dim, ms.n_heads, ms.n_kv_heads, ms.head_dim,
            ms.layers, 1, mesh=spec.mesh, attention=attn_p, mlp=mlp_p,
            batch=1, norm_per_module_residual=ms.norm_per_module_residual,
        )
        study_disp = {}
        for d_us in dispatch_grid_us:
            hw = local_analytical.HardwareResources(dispatch_seconds=d_us * 1e-6)
            study_disp[str(d_us)] = {
                k: local_analytical.estimate_local_cost(shapes, dtypes, hw, registry[k].policy).total_delta_seconds * 1000.0
                for k in DI_NAMES
            }
        study_l1 = {}
        for l1_gbs in l1_bw_grid_gbs:
            hw = local_analytical.HardwareResources(l1_noc_bytes_per_second=l1_gbs * 1e9)
            study_l1[str(int(l1_gbs))] = {
                k: local_analytical.estimate_local_cost(shapes, dtypes, hw, registry[k].policy).total_delta_seconds * 1000.0
                for k in DI_NAMES
            }
        sweeps[spec.study_id] = {"dispatch_us": study_disp, "l1_bw_gbs": study_l1}
    return {"dispatch_grid_us": list(dispatch_grid_us), "l1_bw_grid_gbs": list(l1_bw_grid_gbs), "studies": sweeps}


def _predict_multimesh_joint() -> dict:
    """Run joint_selection.rank_complete_plans cleanly per model across its studied meshes."""
    study_by_id = {s.study_id: s for s in DI_STUDIES}
    out = {}
    for model_key, sids in MULTI_MESH_MODELS.items():
        ms = MODELS[model_key]
        mshapes = _model_shapes_for(ms)
        wl = _decode_workload(ms, decode_steps=200)
        specs = [study_by_id[sid] for sid in sids]
        mesh_plans = [mesh.PLANS[s.mesh] for s in specs]
        host_args, options, _ = _host_context_for(ms, specs[0].mesh, wl)

        with _env_vars(AUTO_SHARD_OBJECTIVE="analytical", FORCE_HOST_SAMPLING="1", AUTO_SHARD_JOINT_SELECTION="1"):
            # Original AutoShard (DRAM baseline only across meshes & legal weights)
            orig_ranked = joint.rank_complete_plans(mesh_plans, mshapes, wl, 1024)
            by_mode = {}
            for mode in ("unified", "calibrated_di", "legacy"):
                with _env_vars(AUTO_SHARD_LOCAL_COST_MODEL=mode):
                    ranked = joint.rank_complete_plans(
                        mesh_plans, mshapes, wl, 1024, host_args=host_args, options=options
                    )
                by_mode[mode] = [
                    {
                        "mesh": list(p.mesh.shape),
                        "attention": [p.attention.intermediate_axis, p.attention.model_axis],
                        "mlp": [p.mlp.intermediate_axis, p.mlp.model_axis],
                        "local": p.local.name if p.local is not None else "r_dram__a_dram__m_dram",
                        "analytical_ms": p.analytical_seconds * 1000.0,
                        "local_correction_ms": p.local_correction_seconds * 1000.0,
                        "predicted_ms": p.predicted_seconds * 1000.0,
                    }
                    for p in ranked
                ]
        orig_rows = [
            {
                "mesh": list(p.mesh.shape),
                "attention": [p.attention.intermediate_axis, p.attention.model_axis],
                "mlp": [p.mlp.intermediate_axis, p.mlp.model_axis],
                "local": "r_dram__a_dram__m_dram",
                "analytical_ms": p.analytical_seconds * 1000.0,
                "local_correction_ms": 0.0,
                "predicted_ms": p.predicted_seconds * 1000.0,
            }
            for p in orig_ranked
        ]
        out[model_key] = {
            "studied_meshes": [list(s.mesh) for s in specs],
            "studied_cells": [
                {
                    "study_id": s.study_id,
                    "mesh": list(s.mesh),
                    "attention": list(s.attention_placement),
                    "mlp": list(s.mlp_placement),
                }
                for s in specs
            ],
            "original_unconstrained_top": orig_rows[0],
            "original_all": orig_rows,
            "by_mode": by_mode,
        }
    return out


def predict_manifest(out_path: Path = DEFAULT_PRED_PATH) -> dict:
    """Stage 1: Freeze complete predictions without touching any hardware archives."""
    hw_unf = local_analytical.HardwareResources()
    hw_cal = local_analytical.HardwareResources.calibrated()
    registry = block_execution.registry(include_shape_driven=True)

    di_preds = {
        spec.study_id: _predict_single_study_candidates(spec, DI_NAMES, registry, hw_unf, hw_cal)
        for spec in DI_STUDIES
    }
    one_by_one_preds = {
        spec.study_id: _predict_single_study_candidates(
            spec, DI_PLUS_RES_S_NAMES, registry, hw_unf, hw_cal
        )
        for spec in ONE_BY_ONE_27WAY_STUDIES
    }
    manifest = {
        "schema": "unified_dis_blind_predictions_v1",
        "frozen_model": {
            "git_commit": _git_head(),
            "local_analytical_sha256": hashlib.sha256(
                Path(local_analytical.__file__).read_bytes()
            ).hexdigest(),
            "width_shard_cost_sha256": hashlib.sha256(
                (REPO_ROOT / "models/tt_transformers/tt/auto_shard/width_shard_cost.py").read_bytes()
            ).hexdigest(),
            "joint_selection_sha256": hashlib.sha256(
                Path(joint.__file__).read_bytes()
            ).hexdigest(),
            "unfitted_hardware_resources": asdict(hw_unf),
            "calibrated_di_hardware_resources": asdict(hw_cal),
        },
        "di_15_studies": di_preds,
        "one_by_one_residual_s": one_by_one_preds,
        "sensitivity_pre_eval": _predict_sensitivity(registry),
        "multimesh_joint_plans": _predict_multimesh_joint(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _load_di_study_measurements(spec: FixedStudySpec) -> dict[str, dict]:
    path = REPO_ROOT / spec.archive_relpath
    payload = json.loads(path.read_text())
    samples: dict[str, list[float]] = {}
    if spec.archive_kind == "summary":
        var = payload.get("timing_variability", {})
        meds = payload["median_decode_ms"]
        for k in DI_NAMES:
            if k not in meds:
                continue
            vals = list(var.get(k, {}).get("values_ms") or [meds[k]])
            samples[k] = [float(v) for v in vals]
    else:
        for run in payload["runs"]:
            if run.get("status") != "passed":
                continue
            cand = run.get("candidate")
            if cand not in DI_NAMES:
                continue
            log_path = REPO_ROOT / run["log"]
            matches = AVG_SPEED_RE.findall(log_path.read_text(errors="replace"))
            if matches:
                samples.setdefault(cand, []).append(float(matches[-1]))
    return {
        k: {
            "n": len(v),
            "median_ms": statistics.median(v),
            "stdev_ms": statistics.stdev(v) if len(v) > 1 else 0.0,
            "min_ms": min(v),
            "max_ms": max(v),
        }
        for k, v in samples.items()
    }


def _load_27way_strict_eligible(spec: FixedStudySpec, expected_grid: list[int]) -> tuple[dict[str, dict], list[dict]]:
    study_dir = REPO_ROOT / spec.archive_relpath
    admission = json.load(gzip.open(study_dir / "admission.json.gz", "rt"))
    summary = json.loads((study_dir / "summary.json").read_text())
    meds = summary["median_decode_ms"]
    var = summary.get("timing_variability", {})
    eligible = {}
    excluded = []
    for name in DI_PLUS_RES_S_NAMES:
        val = admission["candidate_matrix"][name]
        ok = (
            val["execution_passed"]
            and val["placement_match"]
            and val["trace_correct"]
            and val["strict_profile_eligible"]
            and all(r["execution_status"] == "passed" for r in val["runs"])
        )
        if not ok:
            excluded.append({"candidate": name, "reason": "failed strict admission or execution gate"})
            continue
        if name.startswith("r_auto__"):
            obs_grid = None
            for run in val["runs"]:
                for obs in run["placement_observations"]:
                    if obs["role"] == "residual":
                        m = MEM_END_RE.search(obs["memory"])
                        if m:
                            obs_grid = [int(m.group(1)) + 1, int(m.group(2)) + 1]
                        break
                if obs_grid:
                    break
            if obs_grid != expected_grid:
                excluded.append({
                    "candidate": name,
                    "reason": "observed residual S grid differs from current analytical choice",
                    "observed_grid": obs_grid,
                    "expected_grid": expected_grid,
                })
                continue
        vals = list(var.get(name, {}).get("values_ms") or [meds[name]])
        eligible[name] = {
            "n": len(vals),
            "median_ms": float(meds[name]),
            "stdev_ms": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "min_ms": min(float(v) for v in vals),
            "max_ms": max(float(v) for v in vals),
        }
    return eligible, excluded


def _score_study(
    cands: list[str],
    pred_dict: dict[str, dict],
    meas: dict[str, dict],
    ref: str,
) -> dict:
    meas_meds = {k: meas[k]["median_ms"] for k in cands}
    meas_deltas = {k: meas_meds[k] - meas_meds[ref] for k in cands}
    meas_winner = min(cands, key=lambda k: (meas_meds[k], k))
    best_ms = meas_meds[meas_winner]

    def _for_key(score_key: str) -> dict:
        ref_val = pred_dict[ref][score_key]
        deltas = {k: pred_dict[k][score_key] - ref_val for k in cands}
        pick = min(cands, key=lambda k: (deltas[k], k))
        regret = (meas_meds[pick] - best_ms) / best_ms * 100.0
        imp = (meas_meds[ref] - meas_meds[pick]) / meas_meds[ref] * 100.0
        mae = statistics.mean(abs(deltas[k] - meas_deltas[k]) for k in cands)
        sp = spearman([deltas[k] for k in cands], [meas_deltas[k] for k in cands])
        gap = meas[pick]["median_ms"] - best_ms
        comb_sd = math.sqrt(meas[pick]["stdev_ms"] ** 2 + meas[meas_winner]["stdev_ms"] ** 2)
        overlap = meas[pick]["min_ms"] <= meas[meas_winner]["max_ms"]
        return {
            "pick": pick,
            "pick_short": SHORT_CODE.get(pick, pick),
            "exact_winner": pick == meas_winner,
            "regret_pct": regret,
            "improvement_vs_ref_pct": imp,
            "delta_mae_ms": mae,
            "spearman": sp,
            "within_noise": gap <= 0.0 or gap <= comb_sd or overlap,
            "gap_ms": gap,
            "combined_stdev_ms": comb_sd,
            "deltas_ms": deltas,
        }

    always_ddd = (
        (meas_meds["r_dram__a_dram__m_dram"] - best_ms) / best_ms * 100.0
        if "r_dram__a_dram__m_dram" in meas_meds
        else None
    )
    always_idi = (
        (meas_meds["r_l1__a_dram__m_l1"] - best_ms) / best_ms * 100.0
        if "r_l1__a_dram__m_l1" in meas_meds
        else None
    )
    always_iii = (
        (meas_meds["r_l1__a_l1__m_l1"] - best_ms) / best_ms * 100.0
        if "r_l1__a_l1__m_l1" in meas_meds
        else None
    )
    return {
        "n_candidates": len(cands),
        "reference_candidate": ref,
        "measured_winner": meas_winner,
        "measured_winner_short": SHORT_CODE.get(meas_winner, meas_winner),
        "measured_best_ms": best_ms,
        "oracle_improvement_vs_ref_pct": (meas_meds[ref] - best_ms) / meas_meds[ref] * 100.0,
        "always_ddd_regret_pct": always_ddd,
        "always_idi_regret_pct": always_idi,
        "always_iii_regret_pct": always_iii,
        "unified": _for_key("unified_delta_ms"),
        "calibrated_di": _for_key("calibrated_di_delta_ms"),
        "legacy": _for_key("legacy_delta_ms"),
    }


def _agg_model_block(items: list[dict], strategy: str) -> dict:
    return {
        "n_studies": len(items),
        "exact_winners": sum(1 for it in items if it[strategy]["exact_winner"]),
        "within_noise": sum(1 for it in items if it[strategy]["within_noise"]),
        "mean_spearman": statistics.mean(it[strategy]["spearman"] for it in items),
        "mean_delta_mae_ms": statistics.mean(it[strategy]["delta_mae_ms"] for it in items),
        "mean_regret_pct": statistics.mean(it[strategy]["regret_pct"] for it in items),
        "mean_improvement_vs_ref_pct": statistics.mean(
            it[strategy]["improvement_vs_ref_pct"] for it in items
        ),
    }


def evaluate_replay(
    pred_path: Path = DEFAULT_PRED_PATH,
    eval_json_path: Path = DEFAULT_EVAL_JSON,
    eval_md_path: Path = DEFAULT_EVAL_MD,
    single_chip_eval_path: Path | None = None,
) -> dict:
    manifest = json.loads(pred_path.read_text())
    single_chip_s, single_chip_s_metadata = _load_current_single_chip_s(
        single_chip_eval_path, manifest
    )

    # 1. Fixed-mesh 15 D/I studies
    di_results = {}
    di_raw_meds = {}
    for spec in DI_STUDIES:
        meas = _load_di_study_measurements(spec)
        di_raw_meds[spec.study_id] = meas
        cands = [k for k in DI_NAMES if k in meas]
        res = _score_study(
            cands,
            manifest["di_15_studies"][spec.study_id]["candidates"],
            meas,
            spec.reference_candidate,
        )
        res["split"] = spec.split
        res["model_name"] = spec.model_key
        res["mesh"] = list(spec.mesh)
        di_results[spec.study_id] = res

    di_summaries = {}
    for split_key, split_set in (
        ("calibration_7", {"calibration"}),
        ("heldout_7_complete", {"heldout"}),
        ("heldout_8_with_partial", {"heldout", "heldout_partial"}),
        ("all_15", {"calibration", "heldout", "heldout_partial"}),
    ):
        sub = [v for v in di_results.values() if v["split"] in split_set]
        ddd = [v["always_ddd_regret_pct"] for v in sub if v["always_ddd_regret_pct"] is not None]
        idi = [v["always_idi_regret_pct"] for v in sub if v["always_idi_regret_pct"] is not None]
        iii = [v["always_iii_regret_pct"] for v in sub if v["always_iii_regret_pct"] is not None]
        di_summaries[split_key] = {
            "n_studies": len(sub),
            "always_ddd_regret_pct": statistics.mean(ddd) if ddd else None,
            "always_idi_regret_pct": statistics.mean(idi) if idi else None,
            "always_iii_regret_pct": statistics.mean(iii) if iii else None,
            "oracle_improvement_vs_ref_pct": statistics.mean(
                v["oracle_improvement_vs_ref_pct"] for v in sub
            ),
            "unified": _agg_model_block(sub, "unified"),
            "calibrated_di": _agg_model_block(sub, "calibrated_di"),
            "legacy": _agg_model_block(sub, "legacy"),
        }

    # 2. Dispatch & L1-BW sensitivity across all 15 D/I studies (unfitted)
    sens_pred = manifest["sensitivity_pre_eval"]
    dispatch_sens = {}
    for d_us_str in (str(x) for x in sens_pred["dispatch_grid_us"]):
        regs, sps, maes, wins, picks = [], [], [], 0, []
        for spec in DI_STUDIES:
            meas = di_raw_meds[spec.study_id]
            cands = [k for k in DI_NAMES if k in meas]
            ref = spec.reference_candidate
            preds_raw = sens_pred["studies"][spec.study_id]["dispatch_us"][d_us_str]
            deltas = {k: preds_raw[k] - preds_raw[ref] for k in cands}
            mdeltas = {k: meas[k]["median_ms"] - meas[ref]["median_ms"] for k in cands}
            pick = min(cands, key=lambda k: (deltas[k], k))
            best = min(cands, key=lambda k: (meas[k]["median_ms"], k))
            regs.append((meas[pick]["median_ms"] - meas[best]["median_ms"]) / meas[best]["median_ms"] * 100.0)
            sps.append(speman_val := spearman([deltas[k] for k in cands], [mdeltas[k] for k in cands]))
            maes.append(statistics.mean(abs(deltas[k] - mdeltas[k]) for k in cands))
            wins += int(pick == best)
            picks.append(f"{spec.study_id}:{SHORT_CODE[pick]}")
        dispatch_sens[d_us_str] = {
            "mean_regret_pct": statistics.mean(regs),
            "mean_spearman": statistics.mean(sps),
            "mean_mae_ms": statistics.mean(maes),
            "exact_winners": wins,
            "picks_summary": picks,
        }

    l1_sens = {}
    for l1_str in (str(int(x)) for x in sens_pred["l1_bw_grid_gbs"]):
        regs, sps, maes, wins = [], [], [], 0
        for spec in DI_STUDIES:
            meas = di_raw_meds[spec.study_id]
            cands = [k for k in DI_NAMES if k in meas]
            ref = spec.reference_candidate
            preds_raw = sens_pred["studies"][spec.study_id]["l1_bw_gbs"][l1_str]
            deltas = {k: preds_raw[k] - preds_raw[ref] for k in cands}
            mdeltas = {k: meas[k]["median_ms"] - meas[ref]["median_ms"] for k in cands}
            pick = min(cands, key=lambda k: (deltas[k], k))
            best = min(cands, key=lambda k: (meas[k]["median_ms"], k))
            regs.append((meas[pick]["median_ms"] - meas[best]["median_ms"]) / meas[best]["median_ms"] * 100.0)
            sps.append(spearman([deltas[k] for k in cands], [mdeltas[k] for k in cands]))
            maes.append(statistics.mean(abs(deltas[k] - mdeltas[k]) for k in cands))
            wins += int(pick == best)
        l1_sens[l1_str] = {
            "mean_regret_pct": statistics.mean(regs),
            "mean_spearman": statistics.mean(sps),
            "mean_mae_ms": statistics.mean(maes),
            "exact_winners": wins,
        }

    # 3. 1x1 D/I + strict Residual-S comparison across all 5 paper models
    s_1x1_results = {}
    for spec in ONE_BY_ONE_27WAY_STUDIES:
        pred_block = manifest["one_by_one_residual_s"][spec.study_id]
        eligible, excluded = _load_27way_strict_eligible(
            spec, pred_block["expected_residual_s_grid"]
        )
        cands = [k for k in DI_PLUS_RES_S_NAMES if k in eligible]
        res = _score_study(cands, pred_block["candidates"], eligible, "r_dram__a_dram__m_dram")
        res["split"] = spec.split
        res["model_name"] = spec.model_key
        res["excluded_candidates"] = excluded
        s_1x1_results[spec.study_id] = res

    s_1x1_list = list(s_1x1_results.values())
    s_1x1_summary = {
        "n_studies": len(s_1x1_list),
        "always_ddd_regret_pct": statistics.mean(v["always_ddd_regret_pct"] for v in s_1x1_list),
        "always_idi_regret_pct": statistics.mean(v["always_idi_regret_pct"] for v in s_1x1_list),
        "oracle_improvement_vs_ref_pct": statistics.mean(v["oracle_improvement_vs_ref_pct"] for v in s_1x1_list),
        "unified": _agg_model_block(s_1x1_list, "unified"),
        "calibrated_di": _agg_model_block(s_1x1_list, "calibrated_di"),
        "legacy": _agg_model_block(s_1x1_list, "legacy"),
    }

    # 4. Complete Inter-Chip + Intra-Chip Multi-Mesh Evaluation (Req #7)
    multimesh_eval = {}
    multimesh_coverage = {}
    study_by_id = {s.study_id: s for s in DI_STUDIES}
    for model_key, pred_m in manifest["multimesh_joint_plans"].items():
        # Build lookup of measured median decode ms keyed by (tuple(mesh), tuple(attn), tuple(mlp), local_name)
        measured_lookup: dict[tuple, float] = {}
        cell_meta = {}
        measured_single_chip_s = {}
        predicted_plan_keys = {
            (tuple(r["mesh"]), tuple(r["attention"]), tuple(r["mlp"]), r["local"])
            for r in pred_m["by_mode"]["unified"]
        }
        for cell in pred_m["studied_cells"]:
            sid = cell["study_id"]
            key_cell = (tuple(cell["mesh"]), tuple(cell["attention"]), tuple(cell["mlp"]))
            cell_meta[key_cell] = sid
            meas = di_raw_meds[sid]
            for cname, stat in meas.items():
                measured_lookup[(*key_cell, cname)] = stat["median_ms"]

            # Add current S measurements only at the matching 1x1, unsharded
            # cross-chip plan. Other meshes have no source-matched S timings.
            spec = study_by_id[sid]
            if (
                tuple(cell["mesh"]) == (1, 1)
                and tuple(cell["attention"]) == (None, None)
                and tuple(cell["mlp"]) == (None, None)
                and spec.model_key == model_key
            ):
                for cname, stat in single_chip_s.get(model_key, {}).items():
                    key = (*key_cell, cname)
                    if key in predicted_plan_keys:
                        measured_lookup[key] = stat["median_ms"]
                        measured_single_chip_s[cname] = stat

        measured_local_policies = sorted({key[-1] for key in measured_lookup})
        multimesh_coverage[model_key] = {
            "measured_complete_plan_count": len(measured_lookup),
            "predicted_complete_plan_count": len(pred_m["by_mode"]["unified"]),
            "measured_mesh_weight_cells": len(pred_m["studied_cells"]),
            "measured_meshes": sorted({tuple(cell["mesh"]) for cell in pred_m["studied_cells"]}),
            "measured_local_policy_count": len(measured_local_policies),
            "measured_local_policies": measured_local_policies,
            "measured_space_includes_shape_sharded_s": any("auto" in name for name in measured_local_policies),
            "numerical_status": (
                "archived D/I rows are not joined per-plan; current 1x1 S numerical gate status is included in single_chip_s_measurements; performance-only oracle"
                if measured_single_chip_s
                else "not joined per plan in these multi-mesh timing archives; performance-only comparison"
            ),
            "single_chip_s_measurement_count": len(measured_single_chip_s),
            "single_chip_s_policies": sorted(measured_single_chip_s),
            "single_chip_s_measurements": measured_single_chip_s,
            "unconstrained_unified_top_measured": (
                tuple(pred_m["by_mode"]["unified"][0]["mesh"]),
                tuple(pred_m["by_mode"]["unified"][0]["attention"]),
                tuple(pred_m["by_mode"]["unified"][0]["mlp"]),
                pred_m["by_mode"]["unified"][0]["local"],
            ) in measured_lookup,
            "per_cell_measurement_counts": {
                cell["study_id"]: len(di_raw_meds[cell["study_id"]])
                for cell in pred_m["studied_cells"]
            },
        }

        oracle_key = min(measured_lookup, key=measured_lookup.get)
        oracle_ms = measured_lookup[oracle_key]

        def _row_key(r: dict) -> tuple:
            return (tuple(r["mesh"]), tuple(r["attention"]), tuple(r["mlp"]), r["local"])

        def _row_cell(r: dict) -> tuple:
            return (tuple(r["mesh"]), tuple(r["attention"]), tuple(r["mlp"]))

        # Filter to measured (mesh, weight, local) plans for grounded hardware timing comparison
        orig_measured_rows = [r for r in pred_m["original_all"] if _row_key(r) in measured_lookup]
        # Re-rank original AutoShard among measured cells preserving its exact analytical order!
        orig_pick_measured = orig_measured_rows[0]
        orig_ms = measured_lookup[_row_key(orig_pick_measured)]

        # Also check what unconstrained original AutoShard picked (even if different weight pair)
        orig_unconstrained = pred_m["original_unconstrained_top"]

        strategies = {
            "Original AutoShard (DRAM)": {
                "mesh": orig_pick_measured["mesh"],
                "attention": orig_pick_measured["attention"],
                "mlp": orig_pick_measured["mlp"],
                "local": orig_pick_measured["local"],
                "measured_ms": orig_ms,
                "regret_vs_oracle_pct": (orig_ms - oracle_ms) / oracle_ms * 100.0,
                "speedup_vs_original_pct": 0.0,
                "unconstrained_differs": _row_cell(orig_unconstrained) != _row_cell(orig_pick_measured),
                "unconstrained_cell": orig_unconstrained,
            }
        }

        # Sequential (fix Original AutoShard's mesh + weights, then pick local policy using unified selector)
        fixed_cell = _row_cell(orig_pick_measured)
        unified_on_fixed = [
            r for r in pred_m["by_mode"]["unified"]
            if _row_cell(r) == fixed_cell and _row_key(r) in measured_lookup
        ]
        seq_pick = unified_on_fixed[0]
        seq_ms = measured_lookup[_row_key(seq_pick)]
        strategies["Sequential (Original mesh -> Unified local)"] = {
            "mesh": seq_pick["mesh"],
            "attention": seq_pick["attention"],
            "mlp": seq_pick["mlp"],
            "local": seq_pick["local"],
            "measured_ms": seq_ms,
            "regret_vs_oracle_pct": (seq_ms - oracle_ms) / oracle_ms * 100.0,
            "speedup_vs_original_pct": (orig_ms - seq_ms) / orig_ms * 100.0,
        }

        for mode, label in (
            ("legacy", "Joint (Previous / Legacy selector)"),
            ("calibrated_di", "Joint (Calibrated D/I baseline)"),
            ("unified", "Joint (Unified unfitted model)"),
        ):
            eligible_rows = [
                r for r in pred_m["by_mode"][mode] if _row_key(r) in measured_lookup
            ]
            pick = eligible_rows[0]
            ms_val = measured_lookup[_row_key(pick)]
            unc_top = pred_m["by_mode"][mode][0]
            strategies[label] = {
                "mesh": pick["mesh"],
                "attention": pick["attention"],
                "mlp": pick["mlp"],
                "local": pick["local"],
                "measured_ms": ms_val,
                "regret_vs_oracle_pct": (ms_val - oracle_ms) / oracle_ms * 100.0,
                "speedup_vs_original_pct": (orig_ms - ms_val) / orig_ms * 100.0,
                "unconstrained_top": unc_top,
            }

        strategies["Measured Oracle"] = {
            "mesh": list(oracle_key[0]),
            "attention": list(oracle_key[1]),
            "mlp": list(oracle_key[2]),
            "local": oracle_key[3],
            "measured_ms": oracle_ms,
            "regret_vs_oracle_pct": 0.0,
            "speedup_vs_original_pct": (orig_ms - oracle_ms) / orig_ms * 100.0,
        }
        multimesh_eval[model_key] = strategies

    # Aggregate global multi-mesh regret/speedup across the 6 multi-mesh models
    mm_summary = {}
    strat_names = list(next(iter(multimesh_eval.values())).keys())
    for sname in strat_names:
        rows_s = [m[sname] for m in multimesh_eval.values()]
        mm_summary[sname] = {
            "mean_regret_vs_oracle_pct": statistics.mean(r["regret_vs_oracle_pct"] for r in rows_s),
            "mean_speedup_vs_original_pct": statistics.mean(r["speedup_vs_original_pct"] for r in rows_s),
        }

    report = {
        "schema": "unified_dis_evaluation_v1",
        "frozen_model": manifest["frozen_model"],
        "single_chip_s_augmentation": single_chip_s_metadata,
        "di_15_summaries": di_summaries,
        "di_15_studies": di_results,
        "sensitivity_analysis": {"dispatch_us": dispatch_sens, "l1_bw_gbs": l1_sens},
        "one_by_one_residual_s_summary": s_1x1_summary,
        "one_by_one_residual_s_studies": s_1x1_results,
        "multimesh_joint_summary": mm_summary,
        "multimesh_joint_models": multimesh_eval,
        "multimesh_joint_coverage": multimesh_coverage,
    }
    eval_json_path.parent.mkdir(parents=True, exist_ok=True)
    eval_json_path.write_text(json.dumps(report, indent=2) + "\n")
    eval_md_path.write_text(_format_markdown(report))
    return report


def _format_markdown(report: dict) -> str:
    fm = report["frozen_model"]
    unf = fm["unfitted_hardware_resources"]
    cal = fm["calibrated_di_hardware_resources"]
    lines = [
        "# Unified Analytical D/I/S Cost Model — Frozen Evaluation & Joint Comparison",
        "",
        f"- Frozen `data-placement` commit: `{fm['git_commit']}`",
        f"- `local_analytical.py` SHA-256: `{fm['local_analytical_sha256']}`",
        (
            f"- **Unified (Unfitted) HW Constants**: `BW_DRAM_act={unf['dram_act_bytes_per_second']/1e9:.1f} GB/s` "
            f"(`tech_reports/LLMs/llms.md` §4.6.1), `BW_L1_NOC={unf['l1_noc_bytes_per_second']/1e9:.1f} GB/s` "
            f"(`ttnn/core/operation.cpp` WH bisection), `tau_disp={unf['dispatch_seconds']*1e6:.2f} us` "
            f"([0, 6] us traced op-to-op midpoint from `llms.md` §4.5.5); ZERO fitting to decoder timings."
        ),
        (
            f"- **Calibrated D/I Comparison Baseline**: `BW_DRAM_act={cal['dram_act_bytes_per_second']/1e9:.1f} GB/s`, "
            f"`BW_L1_NOC={cal['l1_noc_bytes_per_second']/1e9:.1f} GB/s`, `tau_disp={cal['dispatch_seconds']*1e6:.2f} us`."
        ),
        "",
        "## 1. Fixed-Mesh Replay Across 15 D/I Studies (Legacy vs Unified Unfitted vs Calibrated D/I)",
        "",
        "| Split | Strategy | Exact Winners | Within Noise | Spearman | Delta MAE (ms) | Mean Regret | Imp vs Ref |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split_key, split_label in (
        ("calibration_7", "Calibration (7)"),
        ("heldout_7_complete", "Held-Out Complete (7)"),
        ("heldout_8_with_partial", "Held-Out w/ `llama31-1x4` (8)"),
        ("all_15", "All D/I Studies (15)"),
    ):
        blk = report["di_15_summaries"][split_key]
        lines.append(
            f"| {split_label} | `Always-DDD` | - | - | - | - | {blk['always_ddd_regret_pct']:.2f}% | 0.00% |"
        )
        lines.append(
            f"| {split_label} | `Always-IDI` | - | - | - | - | {blk['always_idi_regret_pct']:.2f}% | - |"
        )
        for skey, slabel in (
            ("legacy", "Previous Selector (`legacy`)"),
            ("unified", "**Unified (`unfitted`)**"),
            ("calibrated_di", "Calibrated D/I Baseline"),
        ):
            s = blk[skey]
            lines.append(
                f"| {split_label} | {slabel} | {s['exact_winners']}/{s['n_studies']} | "
                f"{s['within_noise']}/{s['n_studies']} | {s['mean_spearman']:+.3f} | "
                f"{s['mean_delta_mae_ms']:.3f} | {s['mean_regret_pct']:.2f}% | "
                f"+{s['mean_improvement_vs_ref_pct']:.2f}% |"
            )

    lines.extend([
        "",
        "### Per-Study Winner, Regret, Spearman, and Latency Improvement",
        "",
        "| Study | Split | N | Legacy Pick | Unified Pick | Calib Pick | Meas Winner | Regret (`Leg / Unf / Cal / DDD / IDI`) | Spearman (`Leg / Unf / Cal`) | Imp vs Ref (`Unf / Oracle`) |",
        "|---|---|---:|---|---|---|---|---|---|---|",
    ])
    for sid, r in report["di_15_studies"].items():
        ddd_s = f"{r['always_ddd_regret_pct']:.2f}%" if r["always_ddd_regret_pct"] is not None else "N/A"
        idi_s = f"{r['always_idi_regret_pct']:.2f}%" if r["always_idi_regret_pct"] is not None else "N/A"
        lines.append(
            f"| `{sid}` | {r['split']} | {r['n_candidates']} | `{r['legacy']['pick_short']}` | "
            f"`{r['unified']['pick_short']}` | `{r['calibrated_di']['pick_short']}` | "
            f"`{r['measured_winner_short']}` | "
            f"{r['legacy']['regret_pct']:.2f}% / **{r['unified']['regret_pct']:.2f}%** / "
            f"{r['calibrated_di']['regret_pct']:.2f}% / {ddd_s} / {idi_s} | "
            f"{r['legacy']['spearman']:+.3f} / {r['unified']['spearman']:+.3f} / {r['calibrated_di']['spearman']:+.3f} | "
            f"+{r['unified']['improvement_vs_ref_pct']:.2f}% / +{r['oracle_improvement_vs_ref_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "## 2. Strict-Eligible `1x1` D/I + Residual-S Joint Check (All 5 Paper Models)",
        "",
        "Uses exact strict-numerical-pass and selector-grid-matched observations (MLP-S and Attention-S remain excluded from eligible ranking per numerical gate separation):",
        "",
        "| Model | N Eligible | Legacy Pick | Unified Pick | Calib Pick | Meas Winner | Regret (`Leg / Unf / Cal`) | Spearman (`Leg / Unf / Cal`) | Imp vs DDD (`Leg / Unf / Oracle`) |",
        "|---|---:|---|---|---|---|---|---|---|",
    ])
    for sid, r in report["one_by_one_residual_s_studies"].items():
        lines.append(
            f"| {r['model_name']} | {r['n_candidates']} | `{r['legacy']['pick_short']}` | "
            f"`{r['unified']['pick_short']}` | `{r['calibrated_di']['pick_short']}` | "
            f"`{r['measured_winner_short']}` | "
            f"{r['legacy']['regret_pct']:.2f}% / **{r['unified']['regret_pct']:.2f}%** / "
            f"{r['calibrated_di']['regret_pct']:.2f}% | "
            f"{r['legacy']['spearman']:+.3f} / {r['unified']['spearman']:+.3f} / {r['calibrated_di']['spearman']:+.3f} | "
            f"+{r['legacy']['improvement_vs_ref_pct']:.2f}% / +{r['unified']['improvement_vs_ref_pct']:.2f}% / +{r['oracle_improvement_vs_ref_pct']:.2f}% |"
        )
    s1 = report["one_by_one_residual_s_summary"]
    lines.extend([
        "",
        (
            f"**5-Model Mean (`1x1` D/I + strict Residual-S)**: Legacy mean regret **{s1['legacy']['mean_regret_pct']:.2f}%** "
            f"(Spearman {s1['legacy']['mean_spearman']:+.3f}), "
            f"Unified unfitted mean regret **{s1['unified']['mean_regret_pct']:.2f}%** "
            f"(Spearman **{s1['unified']['mean_spearman']:+.3f}**, mean improvement **+{s1['unified']['mean_improvement_vs_ref_pct']:.2f}%**), "
            f"Calibrated D/I mean regret **{s1['calibrated_di']['mean_regret_pct']:.2f}%** "
            f"(Spearman {s1['calibrated_di']['mean_spearman']:+.3f})."
        ),
        "",
        "## 3. Sensitivity Analysis for Unfitted Parameters (15 D/I Studies)",
        "",
        "### Dispatch Latency Overhead (`BW_DRAM_act = 190 GB/s`, `BW_L1_NOC = 512 GB/s` fixed)",
        "",
        "| `dispatch_seconds` (us) | Exact Winners | Mean Spearman | Mean Delta MAE (ms) | Mean Regret (%) |",
        "|---:|---:|---:|---:|---:|",
    ])
    for d_str, s in report["sensitivity_analysis"]["dispatch_us"].items():
        lines.append(
            f"| {d_str} | {s['exact_winners']}/15 | {s['mean_spearman']:+.3f} | {s['mean_mae_ms']:.3f} | {s['mean_regret_pct']:.2f}% |"
        )
    lines.extend([
        "",
        "### L1/NoC Bandwidth (`BW_DRAM_act = 190 GB/s`, `dispatch_seconds = 3.0 us` fixed)",
        "",
        "| `l1_noc_bytes_per_second` (GB/s) | Exact Winners | Mean Spearman | Mean Delta MAE (ms) | Mean Regret (%) |",
        "|---:|---:|---:|---:|---:|",
    ])
    for l_str, s in report["sensitivity_analysis"]["l1_bw_gbs"].items():
        lines.append(
            f"| {l_str} | {s['exact_winners']}/15 | {s['mean_spearman']:+.3f} | {s['mean_mae_ms']:.3f} | {s['mean_regret_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "## 4. Complete Multi-Mesh Joint Selection (Original vs Sequential vs Joint vs Oracle)",
        "",
        "Across each model's hardware-measured `(mesh, attention_placement, mlp_placement, local_policy)` plans (`batch=1, dp=1` via `joint_selection.rank_complete_plans`):",
        "",
        "| Model | Strategy | Selected Plan `(mesh, attn, mlp, local)` | Meas TPOT (ms) | Regret vs Oracle | Speedup vs Original |",
        "|---|---|---|---:|---:|---:|",
    ])
    for mkey, strats in report["multimesh_joint_models"].items():
        for sname, s in strats.items():
            plan_str = f"`{s['mesh'][0]}x{s['mesh'][1]}`, `{tuple(s['attention'])}` / `{tuple(s['mlp'])}`, `{SHORT_CODE.get(s['local'], s['local'])}`"
            lines.append(
                f"| {mkey} | {sname} | {plan_str} | {s['measured_ms']:.3f} | {s['regret_vs_oracle_pct']:.2f}% | {s['speedup_vs_original_pct']:+.2f}% |"
            )

    lines.extend([
        "",
        "### Aggregate Multi-Mesh Summary (6 Models)",
        "",
        "| Strategy | Mean Global Regret vs Oracle | Mean Speedup vs Original AutoShard |",
        "|---|---:|---:|",
    ])
    for sname, row in report["multimesh_joint_summary"].items():
        lines.append(
            f"| {sname} | {row['mean_regret_vs_oracle_pct']:.2f}% | {row['mean_speedup_vs_original_pct']:+.2f}% |"
        )
    augmentation = report.get("single_chip_s_augmentation")
    scope_note = (
        f" The augmented result adds {sum(x['single_chip_s_measurement_count'] for x in report['multimesh_joint_coverage'].values())} current, source-matched S measurements only for 1x1 plans with no attention/MLP weight split; other measured mesh cells remain D/I-only."
        if augmentation
        else ""
    )
    lines.extend([
        "",
        "### Measurement Coverage and Scope",
        "",
        "The measured oracle is the fastest plan in the measured subset, not an exhaustive global optimum. The archived replay contains no multi-mesh S timing rows. These timing archives are not fully joined to per-plan numerical admission; numerical status remains a separate validation requirement." + scope_note,
        "",
        "| Model | Measured complete plans | Predicted complete plans | Mesh/weight cells | 1x1 current S policies | Local policies measured |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for model_key, row in report["multimesh_joint_coverage"].items():
        local = ", ".join(row["measured_local_policies"])
        lines.append(
            f"| {model_key} | {row['measured_complete_plan_count']} | {row['predicted_complete_plan_count']} | {row['measured_mesh_weight_cells']} | {row['single_chip_s_measurement_count']} | {local} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("predict", "evaluate", "both"), default="both")
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PRED_PATH)
    parser.add_argument("--eval-json", type=Path, default=DEFAULT_EVAL_JSON)
    parser.add_argument("--eval-md", type=Path, default=DEFAULT_EVAL_MD)
    parser.add_argument(
        "--single-chip-eval-json",
        type=Path,
        help="Optionally add exact source-matched 1x1 S timings from the 27-policy evaluation to the multi-mesh measured set",
    )
    args = parser.parse_args()
    if args.stage in ("predict", "both"):
        predict_manifest(args.predictions)
    if args.stage in ("evaluate", "both"):
        report = evaluate_replay(
            args.predictions,
            args.eval_json,
            args.eval_md,
            args.single_chip_eval_json,
        )
        print(json.dumps(report["di_15_summaries"], indent=2))
        print(json.dumps(report["one_by_one_residual_s_summary"], indent=2))
        print(json.dumps(report["multimesh_joint_summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
