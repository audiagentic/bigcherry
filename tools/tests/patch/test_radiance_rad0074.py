"""rad0074: start-up reports the KV capacity per rank and the most one session can hold."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bigcherry.patch import patchset  # noqa: E402
from bigcherry.patcher import apply_all  # noqa: E402
from _vtp_promotion_support import CANDIDATE_COMMIT, PATCHES, load_patch_files, seed_pinned_paths  # noqa: E402
from test_vtp14_n1_rank_code_selection import radiance_checkout  # noqa: E402

PACKAGE = "rad0074_session_beyond_pool"
TARGET = "core/engine_bringup.cpp"


class KvCapacityReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        checkout = radiance_checkout()
        if checkout is None:
            raise unittest.SkipTest("set RADIANCE_SRC to a checkout with the pinned Radiance commit")
        cls.checkout = checkout
        cls.chain = list(patchset.expand_composition("radiance", (PACKAGE,), directory=PATCHES).expanded)
        cls.tmp = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))
        cls.root = Path(cls.tmp.name) / "radiance"
        cls.root.mkdir()
        for name in cls.chain:
            cls.files = load_patch_files(name)
            seed_pinned_paths(checkout, cls.root, cls.files, CANDIDATE_COMMIT)
            results = apply_all(cls.files, cls.root)
            assert all(r.ok for r in results), (name, results)
        cls.after = (cls.root / TARGET).read_text()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_applies_once_idempotent_and_fails_closed_on_an_unknown_source(self):
        self.assertEqual({f.path for f in self.files}, {TARGET})
        self.assertTrue(all(r.ok for r in apply_all(self.files, self.root)))
        self.assertEqual((self.root / TARGET).read_text(), self.after)
        bare = Path(self.tmp.name) / "bare"
        (bare / TARGET).parent.mkdir(parents=True)
        (bare / TARGET).write_text("int main() { return 0; }\n")
        self.assertFalse(all(r.ok for r in apply_all(self.files, bare)))

    def test_the_report_follows_the_engines_own_capacity_line_and_names_both_cases(self):
        self.assertEqual(self.after.count("BC_RSC17_KV_CAPACITY"), 1)
        own = self.after.index('"nothing is lent: it is all the cache\'s");')
        block = self.after[self.after.index("BC_RSC17_KV_CAPACITY"):]
        self.assertLess(own, self.after.index("BC_RSC17_KV_CAPACITY"))
        for line in ('"kv capacity: rank %zu (card %d): %lld tokens in %s of KV cache"',
                     '"kv capacity: one session can hold up to %lld tokens (prompt plus reply), "',
                     '"kv capacity: %lld tokens in all, %.2f sessions of --max-model-len %lld; "'):
            self.assertIn(line, block)

    def test_bc_serve_repeats_the_lines_the_engine_prints(self):
        session = (REPO / "engines/radiance/components/serving/session.cpp").read_text()
        self.assertIn('line.find("kv capacity: ")', session)


if __name__ == "__main__":
    unittest.main()
