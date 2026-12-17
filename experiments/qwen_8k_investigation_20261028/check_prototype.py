"""CPU-only what-if: a sensitivity candidate, not an approved runtime calibration."""
from pathlib import Path
import runpy,sys,json
# Reuse only setup and pure evaluation functions, not the full grid side effects.
source=Path(__file__).with_name('investigate.py').read_text()
exec(compile(source[:source.index('winners,records=evaluate(True)')],__file__,'exec'))
cm.pf.TWO_AXIS_COMPUTE_SCALE=.95
winners,records=evaluate(True)
assert winners==expected,(winners,expected)
pd.DataFrame(records).to_csv(OUT/'prototype_095_decomposition.csv',index=False)
# The original frozen DP tests run against the modified in-memory coefficient.
import pytest
args=[str(SOURCE/'models/tt_transformers/tt/auto_shard/tests/test_dp_ranking.py'),'-q','--override-ini','addopts=']
rc=pytest.main(args)
assert rc==0,rc
(OUT/'prototype_095_validation.json').write_text(json.dumps(dict(cpu_only=True,two_axis_scale=.95,long_context_winners=winners,dp_test_returncode=rc,warning='Sensitivity feasibility only: coefficient chosen to satisfy measured winners, not calibrated from phase evidence. Requires hardware validation before adoption.'),indent=2)+'\n')
