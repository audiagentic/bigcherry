"""Verify the isolated HY01 launch selection without a GPU or model."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent


class Shared(unittest.TestCase):
    def test_no_helper_heat_or_other_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config").mkdir()
            shutil.copy(HERE / "hy41-shared.yaml", root / "config")
            shutil.copy(HERE / "serve.sh", root)
            (root / "hy41-ram.rad").write_bytes(b"fixture")
            server = root / "dev/radiance_home/bin/bc-serve"
            server.parent.mkdir(parents=True)
            server.symlink_to(shutil.which("echo"))
            cmd = ["bash", root / "serve.sh"]
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertIn("serve hy41-shared --configs ", result.stdout)
            for other in ("hy41-owner", "hy41-tp3", "hy41-helpers"):
                result = subprocess.run([*cmd, other], capture_output=True)
                self.assertEqual(result.returncode, 2)
