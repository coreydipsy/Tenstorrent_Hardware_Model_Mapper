#!/usr/bin/env bash
set -euo pipefail

# Persistent controller for the joint placement study. The foreground collector
# is allowed to finish first; every stage below is resumable through the study
# runner's state files and is guarded by its frozen manifest/source identity.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="/home/abhi/miniforge3/envs/metalium/bin/python"
STUDY="$ROOT/experiments/placement_throughput/generated/joint-qwen15-1x4-analytical-20261110"
CHECKPOINT="/home/corey/models/Qwen2.5-1.5B"
RUNTIME="/home/abhi/tt-metal"
FOREGROUND_PID="${FOREGROUND_PID:-2301619}"
LOG="$STUDY/overnight-controller.log"
STATUS="$STUDY/overnight-controller.status.json"

mkdir -p "$STUDY"
exec > >(tee -a "$LOG") 2>&1

stamp() { date -Is; }
status() {
  "$PYTHON" - "$STATUS" "$@" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
data = json.loads(sys.stdin.read()) if not sys.stdin.isatty() else {}
path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
PY
}
record() {
  local stage="$1" state="$2" detail="${3:-}"
  "$PYTHON" - "$STATUS" "$stage" "$state" "$detail" <<'PY'
import json, sys
from datetime import datetime, timezone
from pathlib import Path
p, stage, state, detail = sys.argv[1:]
path = Path(p)
data = json.loads(path.read_text()) if path.exists() else {"stages": {}}
data.setdefault("stages", {})[stage] = {
    "state": state,
    "detail": detail,
    "timestamp": datetime.now(timezone.utc).isoformat(),
}
path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
PY
  echo "$(stamp) stage=$stage state=$state ${detail}"
}

run_stage() {
  local stage="$1"; shift
  record "$stage" running
  "$@"
  record "$stage" passed
}

record handoff waiting "foreground_pid=$FOREGROUND_PID"
while kill -0 "$FOREGROUND_PID" 2>/dev/null; do
  sleep 30
done
record handoff passed "foreground_pid=$FOREGROUND_PID exited"

run_stage collect "$PYTHON" "$ROOT/experiments/placement_throughput/block_placement.py" collect --directory "$STUDY"
run_stage fit "$PYTHON" "$ROOT/experiments/placement_throughput/block_placement.py" fit --directory "$STUDY"
test -f "$STUDY/profile-provisional.json"
run_stage validate "$PYTHON" "$ROOT/experiments/placement_throughput/block_placement.py" validate --directory "$STUDY"
test -f "$STUDY/profile-validated.json"
"$PYTHON" - "$STUDY/profile-index.json" "$STUDY/profile-validated.json" <<'PY'
import json, sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps([str(Path(sys.argv[2]).resolve())]) + "\n")
PY
run_stage smoke "$PYTHON" "$ROOT/experiments/placement_throughput/block_placement.py" smoke --directory "$STUDY"

record stage_b running "validated profile exists; joint execution smoke"
export HF_MODEL="$CHECKPOINT"
export TT_METAL_HOME="$RUNTIME"
export TT_METAL_RUNTIME_ROOT="$RUNTIME"
export MESH_DEVICE=AUTO
export FORCE_MESH=1x4
export AUTO_DP=0
export AUTO_SHARD_OBJECTIVE=analytical
export AUTO_SHARD_JOINT_SELECTION=1
export AUTO_SHARD_JOINT_PROFILES="$STUDY/profile-index.json"
export AUTO_SHARD_OPTIMIZED=0
export FORCE_HOST_SAMPLING=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

"$PYTHON" -m pytest "$ROOT/models/tt_transformers/demo/simple_text_demo_auto_shard.py" \
  -k 'performance and batch-1 and not ci' -q -s \
  -c "$ROOT/pytest.ini" --rootdir="$ROOT" --confcutdir="$ROOT" --color=no \
  --timeout=1800 --batch_size 1 --max_seq_len 4096 --max_generated_tokens 128 \
  --data_parallel 1 --repeat_batches 1 --stop_at_eos 0 --enable_trace \
  --input_prompts="$STUDY/prompts/256.json" --instruct 0 --mode full \
  --page_params '{"page_block_size":64,"page_max_num_blocks_per_dp":64}' \
  > "$STUDY/joint-smoke.log" 2>&1
record stage_b passed "joint-smoke.log"

record stage_c skipped "requires a frozen runner extension for alternate cross-chip weight pairs"
record stage_d skipped "deferred until a focused 2x2 study is explicitly launched"
record pipeline passed "$STUDY"
