import json
from pathlib import Path
import unittest

from bigcherry.release.triage_comment import render


class TriageCommentTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((Path(__file__).parent / "fixtures/pin_triage_stop.json").read_text())

    def test_stop_is_reported_without_diagnostics(self):
        text = render(self.report, 1)
        self.assertIn("Composition stopped", text)
        self.assertIn("Origins needing review 2 · blocked 1", text)
        self.assertIn("| `radiance` | 59 | 0 | 1 |", text)
        self.assertIn("| `radiance-native` | 0 | 0 | 0 |", text)
        self.assertNotIn("private diagnostic", text)

    def test_clean(self):
        self.report["composition"].update(ok=True, sources={})
        self.report["verdict"] = "clean"
        self.assertIn("Composition passed", render(self.report, 0))

    def test_operational_failure_or_inconsistent_status(self):
        for code in (0, 2, 125):
            with self.assertRaises(ValueError):
                render(self.report, code)
