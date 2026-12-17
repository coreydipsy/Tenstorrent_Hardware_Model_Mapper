# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Idle-device checks and bounded resets for Boromir's two PCIe cards."""

import os
from pathlib import Path
import shutil
import subprocess


def devices_idle(device_root=Path("/dev/tenstorrent")):
    devices = sorted(device_root.glob("*"))
    if not devices:
        raise RuntimeError("no /dev/tenstorrent device files visible; launch outside the sandbox")
    if shutil.which("fuser") is None:
        raise RuntimeError("fuser is required to check for other device users")
    check = subprocess.run(["fuser", *map(str, devices)], capture_output=True, text=True, timeout=10)
    if check.returncode != 1 or check.stdout.strip() or check.stderr.strip():
        raise RuntimeError(f"devices are busy or fuser failed: {check.stdout.strip()} {check.stderr.strip()}")


def reset_devices(log, device_root=Path("/dev/tenstorrent")):
    """Reuse the DP sweep's UMD reset and Luwen fallback, with an idle check before each."""
    if not all((device_root / str(index)).exists() for index in (0, 1)):
        raise RuntimeError("both Boromir PCIe device files must be accessible before reset")
    env = dict(os.environ, PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    with Path(log).open("x") as stream:
        for backend in ([], ["--use_luwen"]):
            devices_idle(device_root)
            command = ["timeout", "--signal=TERM", "--kill-after=10s", "60s", "tt-smi", *backend, "-r", "0,1"]
            stream.write(f"Idle check passed. Reset command: {command}\n")
            stream.flush()
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
            if result.returncode == 0:
                return
            stream.write(f"Reset exited {result.returncode}.\n")
            stream.flush()
    raise RuntimeError("both device reset backends failed; inspect reset log")
