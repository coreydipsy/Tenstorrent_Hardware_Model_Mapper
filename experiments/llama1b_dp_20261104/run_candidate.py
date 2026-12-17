"""Pin only mesh and replica count; retain ordinary runtime tensor placement."""
import json,os,sys
from pathlib import Path
sys.path.insert(0,'/tmp/tt-metal-llama1b-dp')

def main():
 import pytest
 from loguru import logger
 from models.tt_transformers.tt.auto_shard.cost_model import mesh_selection as mesh
 record=json.loads(Path(sys.argv[1]).read_text())[int(sys.argv[2])];fields=record['plan'].copy()
 for key in ('shape','open_shape','submesh','dp_source'):
  if isinstance(fields[key],list):fields[key]=tuple(fields[key])
 plan=mesh.MeshPlan(**fields)
 def select(workload=None,memory=None,global_batch_size=None):
  if global_batch_size!=record['global_batch'] or plan.micro_batch*plan.max_split!=global_batch_size:
   raise ValueError('frozen plan disagrees with workload')
  os.environ['TT_MESH_GRAPH_DESC_PATH']=plan.descriptor
  logger.info(f'reference: picked {plan.shape}, data_parallel={plan.max_split}, micro_batch={plan.micro_batch}, global_batch={global_batch_size}')
  return plan
 mesh.select_mesh_plan=select
 sys.argv=['pytest',*sys.argv[3:]];return pytest.main(sys.argv[1:])

if __name__=='__main__':sys.exit(main())
