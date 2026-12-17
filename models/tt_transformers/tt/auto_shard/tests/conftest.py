# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest


@pytest.fixture(autouse=True)
def forbid_hardware(monkeypatch):
    import ttnn

    def forbidden(*args, **kwargs):
        raise AssertionError("Hardware access is forbidden in CPU cost-model tests")

    monkeypatch.setattr(ttnn, "get_arch_name", lambda: "wormhole_b0")
    for name in (
        "get_device_ids",
        "get_pcie_device_ids",
        "get_num_devices",
        "open_mesh_device",
        "open_device",
        "using_distributed_env",
    ):
        monkeypatch.setattr(ttnn, name, forbidden)
    monkeypatch.setattr(ttnn.device, "is_blackhole", forbidden)
    monkeypatch.setattr(ttnn.device, "is_wormhole_b0", forbidden)
    monkeypatch.setattr(ttnn.cluster, "get_cluster_type", forbidden)
