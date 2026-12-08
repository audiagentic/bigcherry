"""rad0076: the KV tiers resolve their copy kernels for the rank that launches them."""
from __future__ import annotations

import os
import re
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bigcherry.patcher import apply_all  # noqa: E402
from _vtp_promotion_support import (CANDIDATE_COMMIT, load_patch_files, seed_pinned_paths,
                                   serving_chain_to)  # noqa: E402
from test_vtp14_n1_rank_code_selection import radiance_checkout  # noqa: E402

PACKAGE = "rad0076_tier_kernels_per_rank"


class TierKernelRankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        checkout = radiance_checkout()
        if checkout is None:
            raise unittest.SkipTest("set RADIANCE_SRC to a checkout with the pinned Radiance commit")
        # the production order up to this patch: later tier patches require it and anchor on its text
        groups = [(name, load_patch_files(name)) for name in serving_chain_to(PACKAGE)]
        cls.files = groups[-1][1]
        cls.tmp = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))
        cls.root = Path(cls.tmp.name) / "radiance"
        cls.root.mkdir()
        seed_pinned_paths(checkout, cls.root, [f for _, group in groups for f in group], CANDIDATE_COMMIT)
        for name, group in groups:
            results = apply_all(group, cls.root)
            assert all(r.ok for r in results), (name, results)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def text(self, path: str) -> str:
        return (self.root / path).read_text()

    def test_requires_the_rank_selection_patch(self):
        manifest = tomllib.loads((REPO / "engines/radiance/patches" / PACKAGE / "patch.toml").read_text())
        self.assertEqual(manifest["requires"], ["rad0016_vtp14_rank_code_selection"])

    def test_applies_on_the_serving_chain_is_idempotent_and_fails_closed(self):
        before = {f.path: self.text(f.path) for f in self.files}
        self.assertTrue(all(r.ok for r in apply_all(self.files, self.root)))
        self.assertEqual({f.path: self.text(f.path) for f in self.files}, before)
        bare = Path(self.tmp.name) / "bare"
        for f in self.files:
            (bare / f.path).parent.mkdir(parents=True, exist_ok=True)
            (bare / f.path).write_text("int main() { return 0; }\n")
        self.assertFalse(any(r.ok for r in apply_all(self.files, bare)))

    def test_both_lookups_name_the_rank_and_the_engine_passes_its_rank_index(self):
        executor = self.text("core/runtime/tierexec.cpp")
        for op in ('"gather_rows",  q', '"scatter_rows", q'):
            self.assertIn(f"reg->resolve({op}, RAD_DOMAIN_DEVICE, nullptr, nullptr, code_rank);", executor)
        # every device lookup names the rank; upstream's other lookups are host ones, which have no per-card code
        for call in re.findall(r"reg->resolve\([^;]*;", executor):
            self.assertTrue("code_rank);" in call if "RAD_DOMAIN_DEVICE" in call else "RAD_DOMAIN_HOST" in call, call)
        engine = self.text("core/engine_bringup.cpp")
        self.assertEqual(engine.count("tierx.configure("), 1)
        call = engine[engine.index("tierx.configure("):]
        self.assertIn("(int)(&r - &ranks_[0]))", call[:call.index("!= RAD_OK")])


if __name__ == "__main__":
    unittest.main()
