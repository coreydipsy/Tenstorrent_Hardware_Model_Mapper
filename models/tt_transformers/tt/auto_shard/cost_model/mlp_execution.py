"""Measured local MLP decode estimator, independent of cross-chip placement.

No hardware or numerical libraries are imported at module load. Unknown domains
retain the existing policy. Calibration is opt-in and tied to execution sources.
"""

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path

from ..mlp_local_layout import plan_mlp


@dataclass(frozen=True)
class MLPCandidate:
    name: str
    memory: str
    grid: tuple | None = None
    gate_block: int = 1
    down_block: int = 1
    subblock: int = 1
    budget: int = 262144

    @property
    def family(self):
        return "sharded" if self.grid else self.memory

    def policy(self, base):
        return replace(
            base,
            mlp=self.memory,
            mlp_layout="width_sharded" if self.grid else "interleaved",
            mlp_core_grid=self.grid,
            mlp_gate_block_w=self.gate_block,
            mlp_down_block_w=self.down_block,
            mlp_out_subblock_w=self.subblock,
            mlp_l1_tensor_budget_bytes=self.budget,
        )

    def feasible(
        self, dim, hidden, capacity, input_dtype="bfloat16", projection_dtype="bfloat8_b", product_dtype="bfloat8_b"
    ):
        if not self.grid:
            return True
        try:
            plan = plan_mlp(
                (1, 1, 32, dim),
                (1, 1, dim, hidden),
                (1, 1, hidden, dim),
                self.grid,
                input_dtype,
                projection_dtype,
                product_dtype,
                self.budget,
                gate_block_w=self.gate_block,
                down_block_w=self.down_block,
                out_subblock_w=self.subblock,
            )
            return plan.tensor_peak_bytes_per_core + plan.workspace_reserve_bytes <= capacity
        except ValueError:
            return False


CANDIDATES = (MLPCandidate("dram", "dram"), MLPCandidate("l1", "l1")) + tuple(
    MLPCandidate(f"sharded_{cores}_b2", "l1", (cores, 1), 2, 2, 2, 524288) for cores in (2, 4, 8)
)


def weight_bytes(dim, hidden):
    """Two BF4 matrices and one BF8 matrix, including BFP tile metadata."""
    return dim * hidden / 1024 * (2 * 576 + 1088)


def feature(candidate, dim, hidden):
    return weight_bytes(dim, hidden) / (math.prod(candidate.grid) if candidate.grid else 1) / 1e6


def estimate(candidate, dim, hidden, coefficients):
    bounds = coefficients.get("prediction_bounds")
    if bounds is not None:
        keys = {"min_dim", "max_dim", "min_hidden", "max_hidden"}
        if (
            not isinstance(bounds, dict)
            or set(bounds) != keys
            or any(type(v) is not int or v <= 0 for v in bounds.values())
            or bounds["min_dim"] > bounds["max_dim"]
            or bounds["min_hidden"] > bounds["max_hidden"]
        ):
            raise ValueError("Invalid local MLP prediction bounds")
        if not (
            bounds["min_dim"] <= dim <= bounds["max_dim"] and bounds["min_hidden"] <= hidden <= bounds["max_hidden"]
        ):
            raise ValueError("Outside calibrated local MLP prediction bounds")
    terms = coefficients[candidate.family]
    intercept = (
        terms["intercept_ms"]
        if "intercept_ms_by_cores" not in terms
        else terms["intercept_ms_by_cores"][str(math.prod(candidate.grid))]
    )
    if any(
        type(value) not in (int, float) or not math.isfinite(value) or value < 0
        for value in (intercept, terms["ms_per_mb"])
    ):
        raise ValueError("MLP calibration coefficients must be finite and nonnegative")
    value = intercept + terms["ms_per_mb"] * feature(candidate, dim, hidden)
    floors = terms.get("floor_ms_by_cores")
    if floors is not None:
        if not candidate.grid:
            raise ValueError("Local MLP latency floors require sharded execution")
        floor = floors[str(math.prod(candidate.grid))]
        if type(floor) not in (int, float) or not math.isfinite(floor) or floor < 0:
            raise ValueError("Local MLP latency floors must be finite and nonnegative")
        value = max(value, floor)
    return value


def choose(coefficients, names, dim, hidden, capacity):
    valid = [c for c in CANDIDATES if c.name in names and c.feasible(dim, hidden, capacity)]
    return min(valid, key=lambda c: (estimate(c, dim, hidden, coefficients), c.name)) if valid else None


def execution_sources():
    root = Path(__file__).resolve().parents[5]
    names = ["act_layout.py", "mlp_local_layout.py", "mlp_auto_shard.py"]
    directory = Path(__file__).resolve().parent.parent
    return {
        str((directory / name).relative_to(root)): hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in names
    }


def kernel_signature(module):
    return [
        [
            str(getattr(kernel, key))
            for key in ("math_fidelity", "math_approx_mode", "fp32_dest_acc_en", "packer_l1_acc")
        ]
        for kernel in (module.li_ff1_3_compute_kernel_cfg, module.li_ff2_compute_kernel_cfg)
    ]


@lru_cache(maxsize=8)
def load_calibration(path, mtime):
    data = json.loads(Path(path).read_text())
    if data.get("schema") not in (1, 2, 3) or not isinstance(data.get("coefficients"), dict):
        raise ValueError("Unsupported or malformed local MLP calibration")
    try:
        grid_intercepts = data["coefficients"]["sharded"].get("intercept_ms_by_cores")
        if (data["schema"] in (2, 3)) != (grid_intercepts is not None):
            raise ValueError("Local MLP schema/formula mismatch")
        if grid_intercepts is not None and set(grid_intercepts) != {"2", "4", "8"}:
            raise ValueError("Local MLP calibration needs intercepts for grids 2, 4 and 8")
        if any("intercept_ms_by_cores" in data["coefficients"][family] for family in ("dram", "l1")):
            raise ValueError("Interleaved execution cannot use per-grid intercepts")
        floors = data["coefficients"]["sharded"].get("floor_ms_by_cores")
        bounds = data["coefficients"].get("prediction_bounds")
        if data["schema"] == 3:
            if not isinstance(floors, dict) or set(floors) != {"2", "4", "8"} or bounds is None:
                raise ValueError("Local MLP schema 3 requires grid floors and prediction bounds")
        elif floors is not None or bounds is not None:
            raise ValueError("Local MLP floors/bounds require schema 3")
        if bounds is not None and not isinstance(bounds, dict):
            raise ValueError("Invalid local MLP prediction bounds")
        probe_dim, probe_hidden = (bounds["min_dim"], bounds["min_hidden"]) if bounds is not None else (3584, 18944)
        for candidate in CANDIDATES:
            estimate(candidate, probe_dim, probe_hidden, data["coefficients"])
    except (KeyError, TypeError) as exc:
        raise ValueError("Malformed local MLP calibration coefficients") from exc
    return data


def compatible(data, context):
    """Exact production domain; broader shape predictions remain diagnostics."""
    domain = data.get("validated_domain", {})
    return (
        data.get("evaluation", {}).get("passed") is True
        and data.get("real_validation_passed") is True
        and data.get("candidate_registry") == json.loads(json.dumps([asdict(c) for c in CANDIDATES]))
        and data.get("execution_sources") == execution_sources()
        and all(context.get(key) == value for key, value in domain.items())
        and set(domain)
        == {
            "model",
            "dim",
            "hidden",
            "mesh",
            "batch",
            "input_dtype",
            "weight_dtypes",
            "projection_dtype",
            "product_dtype",
            "kernel",
            "runtime_sha256",
            "arch",
            "worker_grid",
        }
    )


@lru_cache(maxsize=1)
def runtime_identity():
    import ttnn
    import ttnn._ttnn

    binary = Path(ttnn._ttnn.__file__)
    return hashlib.sha256(binary.read_bytes()).hexdigest(), str(ttnn.get_arch_name())


def maybe_select(module, x):
    """Freeze one local policy on first decode; manual configuration wins."""
    path = os.environ.get("AUTO_SHARD_MLP_COST_MODEL")
    if not path or getattr(module, "_mlp_execution_resolved", False):
        return
    module._mlp_execution_resolved = True
    manual = (
        module.residency.mlp != "dram"
        or module.residency.mlp_layout != "interleaved"
        or any(
            key in os.environ
            for key in (
                "AUTO_SHARD_ACT_MEM",
                "AUTO_SHARD_MLP_MEM",
                "AUTO_SHARD_MLP_LAYOUT",
                "AUTO_SHARD_MLP_CORE_GRID",
                "AUTO_SHARD_MLP_GATE_BLOCK_W",
                "AUTO_SHARD_MLP_DOWN_BLOCK_W",
                "AUTO_SHARD_MLP_OUT_SUBBLOCK_W",
                "AUTO_SHARD_MLP_L1_TENSOR_BUDGET_BYTES",
            )
        )
    )
    if manual:
        module.mlp_execution_decision = {"reason": "manual policy"}
        return
    import ttnn

    if x.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
        module.mlp_execution_decision = {"reason": "outside calibrated DRAM input boundary"}
        return
    runtime, arch = runtime_identity()
    grid = module.mesh_device.compute_with_storage_grid_size()
    context = dict(
        model=module.args.model_name,
        dim=module.dim,
        hidden=module.hidden_dim,
        mesh=list(module.mesh_device.shape),
        batch=module.args.max_batch_size,
        input_dtype=str(x.dtype),
        weight_dtypes=[str(w.dtype) for w in (module.w1, module.w3, module.w2)],
        projection_dtype=str(module.ccl_dtype),
        product_dtype=str(module.activation_dtype),
        kernel=kernel_signature(module),
        runtime_sha256=runtime,
        arch=arch,
        worker_grid=[grid.x, grid.y],
    )
    data = load_calibration(path, Path(path).stat().st_mtime_ns)
    if not compatible(data, context) or tuple(x.padded_shape) != (1, 1, 32, module.dim):
        module.mlp_execution_decision = {"reason": "outside validated calibration domain"}
        return
    winner = choose(
        data["coefficients"],
        data["eligible_qwen_candidates"],
        module.dim,
        module.hidden_dim,
        ttnn.get_max_worker_l1_unreserved_size(),
    )
    if winner:
        module.residency = winner.policy(module.residency)
        module.mlp_execution_decision = dict(
            candidate=winner.name, estimated_ms=estimate(winner, module.dim, module.hidden_dim, data["coefficients"])
        )
        print(
            f"auto-shard: local MLP cost choice={winner.name} estimated_ms={module.mlp_execution_decision['estimated_ms']:.4f}"
        )
