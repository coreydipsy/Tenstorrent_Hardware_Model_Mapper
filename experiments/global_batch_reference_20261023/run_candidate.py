#!/usr/bin/env python3
"""Run one frozen mesh/DP candidate through the unchanged auto-shard demo."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def frozen_plan(record, mesh):
    fields = dict(record['plan'])
    for name in ('shape', 'submesh', 'dp_source'):
        if fields[name] is not None:
            fields[name] = tuple(fields[name])
    if isinstance(fields['open_shape'], list):
        fields['open_shape'] = tuple(fields['open_shape'])
    plan = mesh.MeshPlan(**fields)
    if plan.micro_batch * plan.max_split != record['global_batch']:
        raise ValueError('frozen candidate does not preserve global batch')
    return plan


def main():
    import os
    import pytest
    from loguru import logger
    from models.tt_transformers.tt.auto_shard.cost_model import mesh_selection as mesh

    record = json.loads(Path(sys.argv[1]).read_text())[int(sys.argv[2])]
    plan = frozen_plan(record, mesh)

    def select_candidate(workload=None, memory=None, global_batch_size=None):
        if global_batch_size != record['global_batch']:
            raise ValueError('requested global batch differs from frozen candidate')
        os.environ['TT_MESH_GRAPH_DESC_PATH'] = plan.descriptor
        logger.info(
            f'reference: picked {plan.shape}, data_parallel={plan.max_split}, '
            f'micro_batch={plan.micro_batch}, global_batch={global_batch_size} '
            f'(opens {plan.open_shape}, submesh {plan.submesh})'
        )
        return plan

    # Force only the mesh/DP choice. The demo and per-layer placement optimizer still run normally.
    mesh.select_mesh_plan = select_candidate
    args = sys.argv[3:]
    sys.argv = ['pytest', *args]  # the demo reads its batch flags from sys.argv at import
    return pytest.main(args)


if __name__ == '__main__':
    sys.exit(main())
