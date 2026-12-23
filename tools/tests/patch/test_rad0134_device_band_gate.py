"""KSR09 integration checks on the pinned Radiance sources. The runtime cases live in the patch."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bigcherry.patcher import apply_all  # noqa: E402
from _vtp_promotion_support import CANDIDATE_COMMIT, load_patch_files, seed_pinned_paths  # noqa: E402
from test_vtp14_n1_rank_code_selection import radiance_checkout  # noqa: E402


class BandGate(unittest.TestCase):
    def test_after_placement_before_weights_and_only_once(self):
        checkout = radiance_checkout()
        if not checkout:
            self.skipTest("set RADIANCE_SRC to the pinned checkout")
        files = load_patch_files("rad0134_device_band_gate")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed_pinned_paths(checkout, root, files, CANDIDATE_COMMIT)
            first = apply_all(files, root)
            self.assertTrue(all(r.ok and r.changed for r in first), first)
            second = apply_all(files, root)
            self.assertTrue(all(r.ok and not r.changed for r in second), second)
            code = (root / "core/engine_bringup.cpp").read_text(encoding="utf-8")
            start = code.index("RAD_TRY(plan());")
            block = code[start:code.index("RAD_TRY(load_weights());", start)]
            self.assertEqual(block.count("rank->plan.check_device_bands("), 1)
            self.assertLess(block.index("if (!device_is_host())"), block.index("check_device_bands("))
            self.assertIn("cfg_.accept_reference_kernels", block)


if __name__ == "__main__":
    unittest.main()
