"""The committed schema and field reference match contract/serving.toml (contract/refresh.py rewrites them)."""
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

REFRESH = Path(__file__).resolve().parents[3] / "engines/radiance/components/serving/contract/refresh.py"


class ServingContractCopiesTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++") or shutil.which("c++"), "requires a C++ compiler")
    def test_committed_copies_are_current(self):
        done = subprocess.run([sys.executable, str(REFRESH), "--check"], capture_output=True, text=True, timeout=300,
                              check=False)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


if __name__ == "__main__":
    unittest.main()
