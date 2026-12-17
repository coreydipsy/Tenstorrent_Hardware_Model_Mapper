"""Validate revised Qwen ranking: default-policy DP first, then no-DP long context."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import sys
import tarfile
import time
from types import SimpleNamespace

ROOT = Path("/home/abhi/tt-metal")
SOURCE = Path("/tmp/tt-metal-qwen-phase-calibrated")
OUT = Path(__file__).resolve().parent
GENERATED = OUT / "generated"
OLD_DP = ROOT / "experiments/qwen_default_sampling_20261026"
OLD_CONTEXT = SOURCE / "experiments/no_dp_workloads/generated"
DEPENDENCY = ROOT / "experiments/max_tp_20261026/generated/status.json"
LLAMA_DEPENDENCY = ROOT / "experiments/max_tp_20261026/llama1b/generated/status.json"
HARDWARE_LOCK = Path("/tmp/tt-metal-hardware-experiments.lock")
PYTHON = "/home/abhi/miniforge3/envs/metalium/bin/python"
TERMINAL = {"complete", "complete_with_failures", "complete_with_gaps"}
sys.path.insert(0, str(SOURCE))
from experiments.no_dp_workloads import run as backend

BASE_PARSE = backend.parse_result
BASE_EXECUTE = backend.execute
OWNED = False


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    backend.write_json(path, value)


def status(state, **extra):
    write(GENERATED / "status.json", dict(state=state, updated=datetime.now(timezone.utc).isoformat(), **extra))


def cpu_guard():
    import ttnn

    def forbidden(*a, **kw):
        raise AssertionError("hardware access forbidden during CPU preparation")

    ttnn.get_arch_name = lambda: "wormhole_b0"
    for name in (
        "get_device_ids",
        "get_pcie_device_ids",
        "get_num_devices",
        "open_mesh_device",
        "open_device",
        "using_distributed_env",
    ):
        setattr(ttnn, name, forbidden)
    ttnn.cluster.serialize_cluster_descriptor = forbidden
    ttnn.cluster.get_cluster_type = forbidden


def old_unset():
    return (
        "AUTO_SHARD_*",
        "FORCE_*",
        "MAX_PREFILL_CHUNK_SIZE",
        "PAD_MLP_CORES",
        "TT_MESH_GRAPH_DESC_PATH",
        "TT_CACHE_PATH",
        "MESH_DEVICE",
        "AUTO_DP",
        "CI",
        "PYTEST_ADDOPTS",
    )

def freeze():
    paths = list((SOURCE / "models/tt_transformers").rglob("*.py"))
    paths += list((SOURCE / "models/common").rglob("*.py"))
    paths += list((SOURCE / "models/demos/multimodal/gemma3").rglob("*.py"))
    paths += list((SOURCE / "experiments/no_dp_workloads").glob("*.py"))
    paths += list(OUT.glob("*.py")) + [
        OUT / "README.md",
        SOURCE / "models/tt_transformers/tt/auto_shard/cost_model/DP_RANKING.md",
        SOURCE / "conftest.py",
        SOURCE / "pytest.ini",
        SOURCE / "models/tt_transformers/demo/sample_prompts/input_data_questions_prefill_128.json",
    ]
    paths += list(GENERATED.rglob("manifest.json")) + list(GENERATED.rglob("candidates.json"))
    paths += list((GENERATED / "long_context/prompts").rglob("*.json"))
    paths += [
        SOURCE / "tt_metal/fabric/mesh_graph_descriptors" / name
        for name in ("n300_2x2_mesh_graph_descriptor.textproto", "n300_2x2_count2_mesh_graph_descriptor.textproto")
    ]
    paths += [
        Path(r["command"][r["command"].index("--input_prompts") + 1])
        for r in json.loads((GENERATED / "long_context/manifest.json").read_text())["runs"]
    ]
    paths += list((SOURCE / 'models/tt_transformers/tt/auto_shard/cost_model').glob('*.md'))
    paths += [OUT/'calibration.json', GENERATED/'long_context/full_host_audit.json']
    write(GENERATED / "source_hashes.json", {str(p): digest(p) for p in sorted(set(paths))})
    with tarfile.open(GENERATED / "sources.tar.gz", "w:gz") as archive:
        for p in sorted(set(paths)):
            archive.add(p, arcname=str(p).lstrip("/"))
    print("Frozen", len(set(paths)), "source/input files.")

def validate_sources():
    for path, expected in json.loads((GENERATED / "source_hashes.json").read_text()).items():
        if digest(path) != expected:
            raise RuntimeError(f"frozen source/input changed: {path}")

def summarize(suite):
    path = GENERATED / suite / "results.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    groups = {}
    for row in rows:
        if row["status"] == "ok":
            groups.setdefault((row["case"], row["selected_mesh"], row.get("dp", 1), row["variant"]), []).append(row)
    stats = []
    for (case, shape, dp, variant), group in groups.items():
        stats.append(
            dict(
                case=case,
                shape=shape,
                dp=dp,
                variant=variant,
                successful=len(group),
                decode_tok_s=statistics.median(r["decode_tok_s"] for r in group),
                timed_phase_proxy_ms=statistics.median(r["timed_phase_proxy_ms"] for r in group),
            )
        )
    write(GENERATED / suite / "summary.json", stats)
    return stats

def execute(item, output, args, state):
    validate_sources()
    row = BASE_EXECUTE(item, output, args, state)
    return row

def prepare():
    source_manifest = ROOT / 'experiments/qwen_sampling_ranking_20261026/generated/long_context/manifest.json'
    target = GENERATED / 'long_context/manifest.json'
    if target.exists():
        raise RuntimeError('already prepared')
    plan = json.loads(source_manifest.read_text())
    for row in plan['runs']:
        row['source_id'] = row['id']
        row['id'] = row['id'].replace('qwen_default_', 'qwen_phase_')
        row['cwd'] = str(SOURCE)
        row['environment']['PYTHONPATH'] = str(SOURCE)
        row['environment']['TT_CACHE_PATH'] = str(GENERATED / 'long_context/cache/qwen')
        old = Path(row['command'][row['command'].index('--input_prompts') + 1])
        new = SOURCE / 'generated/qwen_phase_inputs' / old.name
        new.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(old, new)
        row['command'][row['command'].index('--input_prompts') + 1] = str(new)
    assert len(plan['runs']) == 105
    plan['source_manifest_sha256'] = digest(source_manifest)
    write(target, plan)
    status('prepared', total=105)
    print('Prepared 105 fresh Qwen long-context runs.')


def parse_result(item, data, rc):
    import math
    row = BASE_PARSE(item, data, rc)
    reasons = [row['reason']] if row['reason'] else []
    audit = json.loads((GENERATED / 'long_context/full_host_audit.json').read_text())
    expected = next(r for r in audit if r['id'] == item['id'].rsplit('_r', 1)[0] + '_r1')
    shape = 'x'.join(map(str, expected['selected']['shape']))
    if row['selected_mesh'] != shape:
        reasons.append('selected mesh differs from frozen CPU audit')
    for key in ('ttft_ms','decode_ms','decode_tok_s','timed_phase_proxy_ms'):
        if row[key] is None or not math.isfinite(row[key]) or row[key] <= 0:
            reasons.append('invalid ' + key)
    row.update(status='failed' if reasons else 'ok', reason='; '.join(reasons), sampling_policy='default')
    return row


def queue():
    global OWNED
    with (GENERATED / 'queue.lock').open('a') as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        OWNED = True
        validate_sources()
        with HARDWARE_LOCK.open('a') as hardware:
            status('queued', total=105, pid=os.getpid())
            fcntl.flock(hardware, fcntl.LOCK_EX)
            validate_sources()
            backend.parse_result = parse_result
            backend.execute = execute
            args = SimpleNamespace(runtime_root=ROOT, max_attempts=3, timeout_minutes=30,
                                   retry_failed=True, reset_before_run=True)
            manifest = GENERATED / 'long_context/manifest.json'
            plan = json.loads(manifest.read_text())
            status('running', total=105, pid=os.getpid())
            rc = backend.run(plan['runs'], manifest, manifest.parent, args)
            summarize('long_context')
            status('halted' if rc else 'complete', total=105, returncode=rc)
            return rc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for action in ('prepare','freeze','dry-run','queue'):
        parser.add_argument('--' + action, action='store_true')
    args=parser.parse_args()
    if args.prepare: prepare()
    elif args.freeze: freeze()
    elif args.dry_run:
        validate_sources()
        runs=json.loads((GENERATED/'long_context/manifest.json').read_text())['runs']
        assert len(runs)==105 and len({r['id'] for r in runs})==105
        for row in runs:
            assert 'FORCE_HOST_SAMPLING' not in backend.environment(row,ROOT)
        print('Validated 105 frozen default-sampling runs; no hardware accessed.')
    elif args.queue: return queue()
    else: parser.error('select an action')
    return 0


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt('terminated')))
    try: sys.exit(main())
    except BaseException as error:
        if OWNED and not isinstance(error,SystemExit): status('halted', reason=str(error))
        raise
