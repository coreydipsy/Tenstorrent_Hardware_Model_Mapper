"""Collect the three execution entrypoints with hardware APIs replaced by errors."""

import importlib.util
import json
from pathlib import Path
import subprocess

spec = importlib.util.spec_from_file_location("qwen_preflight", Path(__file__).with_name("run.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
for suite, auto in (("dp", True), ("dp", False), ("long_context", True)):
    items = json.loads((runner.GENERATED / suite / "manifest.json").read_text())["runs"]
    item = next(r for r in items if (r["variant"] == "auto") == auto)
    command = item["command"]
    code = """
import importlib.util,sys,runpy
spec=importlib.util.spec_from_file_location('preflight_runner',sys.argv[1])
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
runner.cpu_guard()
command=__import__('json').loads(sys.argv[2])
if command[1:3]==['-m','pytest']:
    import pytest
    sys.argv=['pytest',*command[3:],'--collect-only']
    raise SystemExit(pytest.main(sys.argv[1:]))
sys.argv=[*command[1:],'--collect-only']
runpy.run_path(command[1],run_name='__main__')
"""
    log = runner.GENERATED / suite / f"collection-{auto}.log"
    with log.open("w") as stream:
        result = subprocess.run(
            ["timeout", "120s", runner.PYTHON, "-c", code, str(Path(runner.__file__)), json.dumps(command)],
            cwd=runner.SOURCE,
            env=runner.backend.environment(item, runner.ROOT),
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    data = log.read_text(errors="replace")
    if result.returncode or "43 deselected / 1 selected" not in data:
        raise RuntimeError(f"collection failed: {log}")
    print("CPU COLLECTION PASSED", suite, "AUTO" if auto else "forced", flush=True)
