"""Host-only device-order safety test for matched demos."""

from types import SimpleNamespace
from unittest import TestCase

from experiments.placement_throughput.pinned_demo import pin_mesh_open


class PinnedDemoTests(TestCase):
    def test_pinned_open_forwards_exact_order_and_rejects_conflict(self):
        seen = []

        def original(*args, **kwargs):
            seen.append((args, kwargs))
            return "mesh"

        runtime = SimpleNamespace(open_mesh_device=original)
        restored = pin_mesh_open(runtime, [0, 1, 2, 3])
        self.assertEqual(runtime.open_mesh_device(mesh_shape=(1, 4)), "mesh")
        self.assertEqual(seen[0][1]["physical_device_ids"], [0, 1, 2, 3])
        with self.assertRaisesRegex(ValueError, "expected"):
            runtime.open_mesh_device(mesh_shape=(1, 4), physical_device_ids=[1, 2, 3, 0])
        self.assertIs(restored, original)
