"""Host-only checks for provenance of paired placement diagnostics."""

import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from experiments.placement_throughput import diagnose_direct_l1 as diagnostic


class PairedDiagnosticTests(TestCase):
    def test_repaired_worker_gets_a_new_diagnostic_identity_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source", root / "diagnostic"
            source.mkdir()
            for relative in ("probe.json", "prompts/768.json", "trajectories/768.json"):
                path = source / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}\n")
            profile = source / "profile-provisional.json"
            profile.write_text("{}\n")
            diagnostic.study.save(source / "freeze.json", {
                "profile_sha256": diagnostic.study.model.file_sha(profile),
            })
            diagnostic.study.save(source / "admission.json", {"complete": True})
            current = diagnostic.study.measurement_sources()
            worker = str(diagnostic.study.WORKER.relative_to(diagnostic.study.ROOT))
            old = dict(current, **{worker: "previous-worker-hash"})
            manifest = {"sources": diagnostic.study.model.execution_sources(), "measurement_sources": old}
            diagnostic.study.save(source / "manifest.json", manifest)
            coefficients = {name: {} for name in (diagnostic.BASELINE, diagnostic.L1_SAFE, diagnostic.DIRECT)}
            with patch.object(diagnostic.study.model, "load_profile", return_value={"coefficients": coefficients}):
                with self.assertRaisesRegex(RuntimeError, "measurement source identity changed"):
                    diagnostic.prepare(source, output, 1)
                prepared = diagnostic.prepare(source, output, 1, refresh_worker_source=True)
            self.assertEqual(prepared["measurement_sources"], current)
            self.assertEqual(diagnostic.study.read(source / "manifest.json"), manifest)
            plan = diagnostic.study.read(output / "diagnostic-plan.json")
            self.assertEqual(plan["source_measurement_sources"], old)
            self.assertEqual(plan["diagnostic_measurement_sources"], current)
