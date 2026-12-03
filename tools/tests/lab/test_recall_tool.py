"""Card-free checks of the long-context recall tool (tools/lab/radiance/recall.py, recall2.py): both run their own offline selftest, which
builds the prompts, calibrates sizes and scores replies against an in-process fake server (good model, recency attractor, unclosed
reasoning, server error, resume)."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

LAB = Path(__file__).resolve().parents[3] / "tools" / "lab" / "radiance"


def run(script: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(LAB / script), *args], capture_output=True, text=True, timeout=300, cwd=LAB)


class RecallToolTests(unittest.TestCase):
    def test_recall_selftest(self) -> None:
        r = run("recall.py", "--selftest")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("PASS", r.stdout)

    def test_recall2_selftest(self) -> None:
        r = run("recall2.py", "--selftest")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("SELFTEST PASS", r.stdout)

    def test_recall2_requires_url(self) -> None:
        self.assertEqual(run("recall2.py").returncode, 2)


if __name__ == "__main__":
    unittest.main()
