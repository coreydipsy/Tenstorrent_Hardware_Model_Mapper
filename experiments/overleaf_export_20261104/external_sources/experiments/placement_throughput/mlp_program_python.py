#!/home/abhi/miniforge3/envs/metalium/bin/python
"""Experiment-only Python launcher for a fixed Qwen MLP program ablation.

Used as run.py --python PATH. It accepts only `-m pytest ...`; production modules
on disk remain untouched. The override is scoped to the core-sharded MLP call.
"""

from pathlib import Path
import runpy
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    if sys.argv[1:3] != ["-m", "pytest"]:
        raise ValueError("This experiment launcher only supports -m pytest")
    import ttnn
    from models.tt_transformers.tt.auto_shard import mlp_local_layout

    execute = mlp_local_layout.execute
    factory = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig

    def experimental_execute(module, x, optimized=False):
        if optimized or (module.dim, module.hidden_dim) != (3584, 18944):
            raise ValueError("This ablation supports only the Qwen2.5-7B reference MLP")
        grid = module.residency.mlp_core_grid
        if grid != (8, 2):
            raise ValueError("This ablation requires the validated 8x2 grid")

        def tuned_factory(**kw):
            n = kw["per_core_N"]
            if n not in (37, 7):
                raise ValueError("Unexpected projection shape")
            kw["in0_block_w"] = 7 if n == 37 else 1
            return factory(**kw)

        with patch.object(ttnn, "MatmulMultiCoreReuseMultiCast1DProgramConfig", tuned_factory):
            return execute(module, x, optimized=optimized)

    print("MLP_STUDY_OVERRIDE: reference Qwen, grid8x2, gate/up block7, down block1", flush=True)
    sys.argv = ["pytest", *sys.argv[3:]]
    with patch.object(mlp_local_layout, "execute", experimental_execute):
        runpy.run_module("pytest", run_name="__main__")


if __name__ == "__main__":
    main()
