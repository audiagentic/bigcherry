"""The fork preview's clone step: an unreachable source host warns and passes, any other failure fails the job."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]


def steps() -> list[dict]:
    workflow = yaml.safe_load((ROOT / ".github/workflows/radiance-fork-preview.yml").read_text(encoding="utf-8"))
    return workflow["jobs"]["preview"]["steps"]


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class ForkPreviewSource(unittest.TestCase):
    def clone(self, git: str) -> tuple[int, str, str]:
        script = next(s for s in steps() if s.get("id") == "source")["run"]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output"
            output.touch()
            # shell functions stand in for git and sleep, so nothing has to be executable in the temporary folder
            run = subprocess.run(["bash", "-c", f"git() {{ {git}; }}\nsleep() {{ :; }}\n{script}"], capture_output=True, text=True,
                                 env={**os.environ, "RUNNER_TEMP": tmp, "GITHUB_OUTPUT": str(output)})
            return run.returncode, output.read_text().strip(), run.stdout

    def test_a_clone_that_works(self):
        self.assertEqual(self.clone("return 0")[:2], (0, "reachable=true"))

    def test_an_unreachable_host_warns_and_passes(self):
        for error in ("The requested URL returned error: 504", "Could not resolve host: codeberg.org",
                      "Failed to connect to codeberg.org port 443", "RPC failed; curl 92", "Operation too slow"):
            with self.subTest(error=error):
                code, output, said = self.clone(f"echo \"fatal: {error}\" >&2; return 128")
                self.assertEqual((code, output), (0, "reachable=false"))
                self.assertIn("::warning", said)

    def test_any_other_failure_fails(self):
        for error in ("repository 'x' not found", "The requested URL returned error: 403", "Authentication failed"):
            with self.subTest(error=error):
                code, output, _ = self.clone(f"echo \"fatal: {error}\" >&2; return 128")
                self.assertEqual((code, output), (1, ""))

    def test_the_tree_is_generated_only_from_a_clone(self):
        generate = [s for s in steps() if "engine-fork generate" in s.get("run", "")]
        self.assertEqual([s["if"] for s in generate], ["steps.source.outputs.reachable == 'true'"])


if __name__ == "__main__":
    unittest.main()
