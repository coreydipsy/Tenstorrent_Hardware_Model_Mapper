#!/usr/bin/env python3
"""Matched-weight-size aspect-ratio probes; development only, no held-out data."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.placement_throughput import collect_mlp_costs as collector
from models.tt_transformers.tt.auto_shard.cost_model import mlp_execution as model
from experiments.placement_throughput.refine_mlp_accuracy import FRESH, DEV, historical

PAIRS = ((256, 2048), (1024, 512), (256, 4096), (128, 4096), (512, 1536), (256, 1536), (128, 2048), (768, 1024))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--session", type=int, choices=(0, 1), required=True)
    opts = parser.parse_args()
    directory = opts.directory.resolve()
    directory.mkdir(exist_ok=True, parents=True)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(
        pairs=PAIRS,
        sources_sha256={
            str(p.relative_to(ROOT)): sha(p) for p in (Path(__file__), Path(collector.__file__), Path(model.__file__))
        },
        execution_sources=model.execution_sources(),
        candidates=[asdict(c) for c in model.CANDIDATES],
        checkpoint=str(opts.checkpoint.resolve()),
        role="development only; matched weight-size probes after initial formulas failed",
    )
    assert not set(PAIRS) & (set(FRESH) | set(DEV) | {(r["dim"], r["hidden"]) for r in historical()})
    path = directory / "manifest.json"
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(manifest))
    else:
        path.write_text(json.dumps(manifest, indent=2) + "\n")
    pairs = PAIRS
    if opts.session:
        pairs = tuple(reversed(pairs))
        model.CANDIDATES = (model.CANDIDATES[0], *reversed(model.CANDIDATES[1:]))
    collector.ADDITIONAL_SHAPES = [(f"transition{d}_{h}", d, h, "transition_development") for d, h in pairs]
    sys.argv = [
        "collect_mlp_costs.py",
        "--checkpoint",
        manifest["checkpoint"],
        "--additional-shapes",
        "--output",
        str(directory / f"session-{opts.session}.json"),
    ]
    collector.main()


if __name__ == "__main__":
    main()
