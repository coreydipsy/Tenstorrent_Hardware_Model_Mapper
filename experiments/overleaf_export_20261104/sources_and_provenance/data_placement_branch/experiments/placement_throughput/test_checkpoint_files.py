import json
from pathlib import Path
import tempfile
import unittest

from experiments.placement_throughput.checkpoint_files import weight_files


class CheckpointFilesTests(unittest.TestCase):
    def test_monolithic_checkpoint_needs_no_fabricated_index(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.safetensors").write_bytes(b"placeholder")
            self.assertEqual(weight_files(root), ["model.safetensors"])
            self.assertFalse((root / "model.safetensors.index.json").exists())

    def test_indexed_shards_are_unique_and_all_required(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "one", "b": "one", "c": "two"}})
            )
            (root / "one").write_bytes(b"placeholder")
            with self.assertRaises(FileNotFoundError):
                weight_files(root)
            (root / "two").write_bytes(b"placeholder")
            self.assertEqual(weight_files(root), ["one", "two"])

    def test_empty_index_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.safetensors.index.json").write_text('{"weight_map": {}}')
            with self.assertRaises(ValueError):
                weight_files(root)


if __name__ == "__main__":
    unittest.main()
