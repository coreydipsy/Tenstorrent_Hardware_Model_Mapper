#!/usr/bin/env python3
"""One untimed joint-plan smoke with construction and decode-layout observations.

This wrapper is intentionally outside the calibration source set. Performance
comparisons use the uninstrumented demo in fresh processes.
"""

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    import pytest
    import ttnn

    from experiments.placement_throughput.pinned_demo import pin_mesh_open
    from experiments.placement_throughput.joint_plan_benchmark import pin_ranked_plan
    from models.tt_transformers.tt.auto_shard import model_auto_shard as production
    from models.tt_transformers.tt.auto_shard.cost_model import joint_selection
    from models.tt_transformers.tt.auto_shard.attention_auto_shard import Attention
    from models.tt_transformers.tt.auto_shard.mlp_auto_shard import MLP
    from models.tt_transformers.tt.common import Mode

    output = Path(os.environ["JOINT_OBSERVATION_PATH"])
    target_path = os.environ.get("JOINT_BENCHMARK_TARGET")
    rank_original = joint_selection.rank_complete_plans
    if target_path:
        target = json.loads(Path(target_path).read_text())

        def rank_and_pin(*args, **kwargs):
            return pin_ranked_plan(rank_original(*args, **kwargs), target)

        joint_selection.rank_complete_plans = rank_and_pin
    observations = {"attention": {}, "mlp": {}, "qkv": {}, "selected": None}
    role_layers = {}
    active_attention = [None]
    model_init = production.Transformer.__init__
    attention_forward = Attention.forward_decode
    mlp_forward = MLP.forward
    linear = ttnn.linear

    def observed_linear(input_tensor, weight, *args, **kwargs):
        module = active_attention[0]
        is_qkv = module is not None and weight is module.wqkv
        result = linear(input_tensor, weight, *args, **kwargs)
        if is_qkv:
            plan = getattr(module.args, "auto_shard_joint_plan", None)
            if plan is None:
                raise RuntimeError("QKV projection ran without a pinned joint plan")
            if plan.local is not None:
                policy = plan.local.policy
                expected = (
                    ttnn.DRAM_MEMORY_CONFIG
                    if policy.attention_qkv_memory == "dram"
                    else policy.memory_config(Mode.DECODE, "attention")
                )
                requested = kwargs.get("memory_config", ttnn.DRAM_MEMORY_CONFIG)
                if (
                    input_tensor.memory_config() != expected
                    or requested != expected
                    or result.memory_config() != expected
                ):
                    raise RuntimeError("QKV projection buffers differ from the selected residency policy")
            observations["qkv"][str(role_layers[id(module)])] = {
                "input_memory": str(input_tensor.memory_config()),
                "requested_output_memory": str(kwargs.get("memory_config", ttnn.DRAM_MEMORY_CONFIG)),
                "output_memory": str(result.memory_config()),
                "program_config": type(kwargs.get("program_config")).__name__
                if kwargs.get("program_config") is not None else None,
            }
        return result

    def model_hook(self, *args, **kwargs):
        try:
            model_init(self, *args, **kwargs)
        except ValueError:
            plan = getattr(kwargs["args"], "auto_shard_joint_plan", None)
            if plan is not None and plan.profile_path:
                from models.tt_transformers.tt.auto_shard.cost_model import block_execution

                expected = block_execution.load_profile(plan.profile_path)["identity"]
                actual = block_execution.runtime_context(
                    kwargs["args"], kwargs["mesh_device"], kwargs.get("paged_attention_config")
                )
                changed = {
                    key: dict(expected=repr(expected.get(key))[:500], actual=repr(actual.get(key))[:500])
                    for key in expected.keys() | actual.keys() if expected.get(key) != actual.get(key)
                }
                output.parent.mkdir(parents=True, exist_ok=True)
                output.with_suffix(".identity-diff.json").write_text(json.dumps(changed, indent=2) + "\n")
            raise
        for layer in self.layers:
            role_layers[id(layer.attention)] = layer.layer_num
            role_layers[id(layer.feed_forward)] = layer.layer_num

    def record(role, module, tensor):
        plan = getattr(module.args, "auto_shard_joint_plan", None)
        if plan is None:
            raise RuntimeError("Joint smoke reached decode without a complete plan")
        selected = {
            "mesh": list(plan.mesh.shape),
            "dp": plan.mesh.max_split,
            "attention": vars(plan.attention),
            "mlp": vars(plan.mlp),
            "local": plan.local.name if plan.local else "DRAM analytical",
            "profile": plan.profile_path,
        }
        previous = observations["selected"]
        if previous is None:
            observations["selected"] = selected
        elif previous != selected:
            raise RuntimeError(
                f"Joint plan changed between decoder modules: first={previous}, current={selected}"
            )
        expected = plan.local.policy if plan.local else module.residency.__class__()
        if module.residency != expected:
            raise RuntimeError("Decode component did not receive the selected local policy")
        if tensor.memory_config() != module.residency.memory_config(Mode.DECODE, role):
            raise RuntimeError(f"{role} output did not use the selected memory configuration")
        if role == "mlp" and module.residency.mlp_layout == "width_sharded" and not getattr(
            module, "local_layout_plan", None
        ):
            raise RuntimeError("Selected sharded MLP program did not execute")
        if role == "attention" and module.residency.attention_layout == "width_sharded" and not getattr(
            module, "attention_local_layout_plan", None
        ):
            raise RuntimeError("Selected sharded attention program did not execute")
        if id(module) not in role_layers:
            raise RuntimeError(f"Unrecognized {role} module in joint smoke")
        row = {
            "placement": vars(module.sharding.placement),
            "memory": str(tensor.memory_config()),
            "policy": module.residency.describe(),
        }
        if role == "mlp" and module.residency.mlp_layout == "width_sharded":
            row["projection_plan"] = module.local_layout_plan.as_dict()
        if role == "attention" and module.residency.attention_layout == "width_sharded":
            row["projection_plan"] = module.attention_local_layout_plan.as_dict()
        observations[role][str(role_layers[id(module)])] = row

    def attention_hook(self, *args, **kwargs):
        active_attention[0] = self
        try:
            result = attention_forward(self, *args, **kwargs)
        finally:
            active_attention[0] = None
        record("attention", self, result)
        return result

    def mlp_hook(self, *args, **kwargs):
        result = mlp_forward(self, *args, **kwargs)
        mode = kwargs.get("mode", args[1] if len(args) > 1 else None)
        if mode == Mode.DECODE:
            record("mlp", self, result)
        return result

    open_original = pin_mesh_open(ttnn, json.loads(os.environ["PINNED_DEVICE_IDS"]))
    ttnn.linear = observed_linear
    production.Transformer.__init__ = model_hook
    Attention.forward_decode = attention_hook
    MLP.forward = mlp_hook
    try:
        code = pytest.main(sys.argv[1:])
    finally:
        ttnn.open_mesh_device = open_original
        ttnn.linear = linear
        production.Transformer.__init__ = model_init
        Attention.forward_decode = attention_forward
        MLP.forward = mlp_forward
        joint_selection.rank_complete_plans = rank_original
    if code:
        raise SystemExit(int(code))
    selected = observations["selected"]
    if selected is None:
        raise RuntimeError("Joint smoke did not execute a complete plan")
    n_layers = int(os.environ["JOINT_EXPECTED_LAYERS"])
    for role in ("attention", "mlp"):
        rows = observations[role]
        if len(rows) != n_layers or any(row["placement"] != selected[role] for row in rows.values()):
            mismatch = next(
                (row for row in rows.values() if row["placement"] != selected[role]), None
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(observations, indent=2, sort_keys=True) + "\n")
            raise RuntimeError(
                f"Observed {role} placements differ from the selected plan: "
                f"selected={selected[role]}, observed={mismatch}, layers={len(rows)}"
            )
    if selected["local"] == "r_dram__a_l1_qkv_l1__m_dram":
        rows = observations["qkv"]
        if len(rows) != n_layers or any(
            row["input_memory"].find("BufferType::L1") < 0
            or row["output_memory"].find("BufferType::L1") < 0
            or row["program_config"] is None
            for row in rows.values()
        ):
            raise RuntimeError("Direct-L1 QKV was not observed on every layer")
    else:
        rows = observations["qkv"]
        if len(rows) != n_layers or any(
            row["input_memory"].find("BufferType::DRAM") < 0
            or row["requested_output_memory"].find("BufferType::DRAM") < 0
            or row["output_memory"].find("BufferType::DRAM") < 0
            for row in rows.values()
        ):
            raise RuntimeError("DRAM-staged QKV was not observed on every layer")
    if len({row["program_config"] for row in observations["qkv"].values()}) != 1:
        raise RuntimeError("QKV projection program configuration changed between layers")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(observations, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
