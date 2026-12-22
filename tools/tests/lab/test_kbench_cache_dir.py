"""rad-kbench writes its reference cache under $RADIANCE_HOME unless told otherwise; a script pointed at an installed
release then changes it and the installer refuses the next install. Every script that launches it names --cache-dir."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LAUNCHERS = (
    "tools/lab/radiance/bc_plugin_ab.py",
    "tools/lab/radiance/expert_layout_ab.py",
    "tools/lab/radiance/kbench_ab.py",
    "tools/lab/radiance/kbench_sweep.py",
    "tools/lab/radiance/libr4d_bc_selection.py",
    "tools/lab/radiance/rum33_window.sh",
    "tools/tests/release/own_rows_output_compare.py",
)


class KbenchCacheDirTests(unittest.TestCase):
    def test_every_launcher_names_a_cache_dir(self):
        for name in LAUNCHERS:
            with self.subTest(name=name):
                self.assertIn("--cache-dir", (ROOT / name).read_text(encoding="utf-8"))
