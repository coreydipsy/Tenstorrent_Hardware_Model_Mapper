#!/home/abhi/miniforge3/envs/metalium/bin/python
"""Experiment-only Qwen 8-core/block-2 integration launcher for run.py."""

from pathlib import Path
import runpy
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    if sys.argv[1:3] != ["-m", "pytest"]:
        raise ValueError("Only -m pytest is supported")
    import ttnn
    from models.tt_transformers.tt.auto_shard import mlp_local_layout

    execute = mlp_local_layout.execute
    factory = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig

    def experimental_execute(module, x, optimized=False):
        if optimized or (module.dim, module.hidden_dim) != (3584, 18944):
            raise ValueError("Only the reference Qwen2.5-7B MLP is validated")
        if module.residency.mlp_core_grid != (8, 1) or module.residency.mlp_l1_tensor_budget_bytes != 524288:
            raise ValueError("This experiment requires grid 8x1 and explicit 512-KiB tensor budget")

        def tuned_factory(**kw):
            if kw["per_core_N"] not in (74, 14):
                raise ValueError("Unexpected projection width")
            kw.update(in0_block_w=2, out_subblock_w=2)
            return factory(**kw)

        with patch.object(ttnn, "MatmulMultiCoreReuseMultiCast1DProgramConfig", tuned_factory):
            return execute(module, x, optimized=optimized)

    print("MLP_BLOCK2_OVERRIDE: Qwen reference, grid8x1, block2, subblock2, tensor budget512KiB", flush=True)
    sys.argv = ["pytest", *sys.argv[3:]]
    with patch.object(mlp_local_layout, "execute", experimental_execute):
        runpy.run_module("pytest", run_name="__main__")


if __name__ == "__main__":
    main()
