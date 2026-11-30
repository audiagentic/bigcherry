"""VTP31 (rad0023): the exact one-shot all-reduce's diagnostic timeline.

Card-free. The pinned-source test applies rad0023 to the pinned Radiance source when a checkout with that tag is reachable
(RADIANCE_SRC, or the workspace's vendor/radiance), and is skipped otherwise.
"""
from __future__ import annotations

import sys
import tomllib
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _vtp_promotion_support import load_patch_files, seed_pinned_paths, CANDIDATE_COMMIT
from test_vtp14_n1_rank_code_selection import radiance_checkout

PKG = REPO / "engines/radiance/patches/rad0023_ar_timeline"


def load():
    return load_patch_files(PKG.name)


class ArTimelineTests(unittest.TestCase):
    def test_metadata_and_recipe(self):
        with (PKG / "patch.toml").open("rb") as f:
            meta = tomllib.load(f)
        with (REPO / "engines/radiance/recipes.toml").open("rb") as f:
            recipe = tomllib.load(f)
        self.assertEqual((meta["order"], meta["state"], meta["kind"]), (23, "validated", "diagnostic"))
        from bigcherry.patch.compose_check import production_ids
        for name, source in recipe["source"].items():
            self.assertEqual(PKG.name in production_ids("radiance", name), name == "radiance-diag")

    def test_inert_without_the_variable(self):
        edits = {e.id: e.text for f in load() for e in f.edits}
        self.assertIn('std::getenv("R4D_AR_TIMELINE")', edits["artl-host"])
        self.assertIn("return (d && *d) ? d : nullptr;", edits["artl-host"])
        self.assertIn("if (!artl_dir()) return nullptr;", edits["artl-host"])
        self.assertIn("if (tlring && b < R4D_ARTL_BLOCKS)", edits["artl-kstart"])
        self.assertIn("if (tl) {", edits["artl-kend"])
        # the stamps index the ring by the device sequence number, not a host counter (replay-safe)
        self.assertIn("(s % R4D_ARTL_RING)", edits["artl-kstart"])

    def test_applies_to_pinned_radiance_source(self):
        checkout = radiance_checkout()
        if checkout is None:
            self.skipTest("no pinned radiance checkout; set RADIANCE_SRC")
        from tempfile import TemporaryDirectory
        from bigcherry.patcher import apply_all
        with TemporaryDirectory() as temp:
            root = Path(temp)
            files = load()
            seed_pinned_paths(checkout, root, files, CANDIDATE_COMMIT)
            self.assertTrue(all(r.ok for r in apply_all(files, root)))
            before = (root / files[0].path).read_bytes()
            self.assertTrue(all(r.ok for r in apply_all(files, root)))
            self.assertEqual(before, (root / files[0].path).read_bytes())


if __name__ == "__main__":
    unittest.main()
