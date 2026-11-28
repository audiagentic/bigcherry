"""rad0073: the running loop treats only RAD_E_FULL as KV pressure."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bigcherry.patcher import apply_all  # noqa: E402
from _vtp_promotion_support import CANDIDATE_COMMIT, load_patch_files, seed_pinned_paths  # noqa: E402
from test_vtp14_n1_rank_code_selection import radiance_checkout  # noqa: E402

PACKAGE = "rad0073_growth_error_status"
TARGET = "core/sched/scheduler.cpp"


class GrowthErrorStatusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        checkout = radiance_checkout()
        if checkout is None:
            raise unittest.SkipTest("set RADIANCE_SRC to a checkout with the pinned Radiance commit")
        cls.tmp = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))
        cls.root = Path(cls.tmp.name) / "radiance"
        cls.files = load_patch_files(PACKAGE)
        seed_pinned_paths(checkout, cls.root, cls.files, CANDIDATE_COMMIT)
        cls.before = (cls.root / TARGET).read_text()
        assert all(r.ok for r in apply_all(cls.files, cls.root))
        cls.after = (cls.root / TARGET).read_text()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_only_a_full_pool_reaches_eviction_and_preemption(self):
        loop = self.after[self.after.index("BC_RSC18_GROWTH_ERROR"):]
        guard = loop.index("if (grew != RAD_E_FULL) {")
        self.assertLess(guard, loop.index("pc_->evict(kEvictBlocks)"))
        self.assertLess(guard, loop.index("preempt_back()"))
        self.assertIn('"kv_allocator", false, true, grew,', loop[:loop.index("pc_->evict(kEvictBlocks)")])

    def test_nothing_else_changes(self):
        start = self.after.index("        int grew = RAD_OK;\n")
        end = self.after.index("            /* The cache gives blocks back before a running request does", start)
        restored = (self.after[:start]
                    + "        while (kv_->ensure_from(r.id, r.n_computed + want, r.n_computed) < 0) {\n"
                    + self.after[end:])
        self.assertEqual(restored, self.before)

    def test_applies_once(self):
        self.assertTrue(all(r.ok for r in apply_all(self.files, self.root)))
        self.assertEqual((self.root / TARGET).read_text(), self.after)


if __name__ == "__main__":
    unittest.main()
