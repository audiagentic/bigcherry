"""rad0030: the fused MLP fold's code-pair scales at their declared group (RUM06). The VTP37 pipeline half is
upstream's since radiance 2.11.0.

Card-free. The pinned-source test applies the production serving-core chain up to rad0030 to the pinned Radiance source when a checkout
with that tag is reachable (RADIANCE_SRC, or the workspace's vendor/radiance), and is skipped otherwise.
"""
from __future__ import annotations

import sys
import tomllib
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bigcherry.patcher import apply_all
from _vtp_promotion_support import assert_promoted_recipe, serving_chain_to, load_patch_files, patched_pinned_source
from test_vtp14_n1_rank_code_selection import radiance_checkout

PATCHES = REPO / "engines/radiance/patches"
PKG = PATCHES / "rad0030_int8_pipelined_prefill"


def load(pkg: Path):
    return load_patch_files(pkg.name)


def chain():
    return serving_chain_to(PKG.name)


class Int8PipelinedPrefillTests(unittest.TestCase):
    def test_metadata_and_recipe(self):
        assert_promoted_recipe(self, PKG.name)
        with (PKG / "patch.toml").open("rb") as f:
            meta = tomllib.load(f)
        self.assertEqual((meta["order"], meta["state"], meta["kind"]), (30, "validated", "enhancement"))
        self.assertEqual(meta["plan-ids"], ["VTP37"])
        self.assertEqual(meta["requires"], ["rad0029_rank_own_split"])
        names = chain()
        # after every patch whose text its anchors match: the mode (rad0020) and the pipelined steps (rad0025-rad0027)
        for earlier in ("rad0020_vtp14_tp3_pipelined_prefill", "rad0027_mixed_one_pipelined_prefill",
                        "rad0029_rank_own_split"):
            self.assertLess(names.index(earlier), names.index(PKG.name))
        self.assertIn("**Plan item:** VTP37", (PKG / "SUMMARY.md").read_text())

    def test_guards_are_unique_and_not_prefixes(self):
        guards = [e.guard for f in load(PKG) for e in f.edits]
        self.assertEqual(len(guards), len(set(guards)))
        for a in guards:
            for b in guards:
                self.assertFalse(a != b and b.startswith(a), (a, b))
        others = [e.guard for name in chain()[:-1] for f in load(PATCHES / name) for e in f.edits]
        for a in guards:
            for b in others:
                self.assertFalse(a == b or a.startswith(b) or b.startswith(a), (a, b))

    def test_applies_to_pinned_radiance_source(self):
        checkout = radiance_checkout()
        if checkout is None:
            self.skipTest("no pinned radiance checkout; set RADIANCE_SRC")
        with patched_pinned_source(checkout, PKG.name) as root:
            for f in load(PKG):
                text = (root / f.path).read_text()
                for e in f.edits:
                    self.assertIn(e.text, text, e.id)
            mlp = (root / "arch/common/rad_block_mlp_q.h").read_text()
            for guard in ("BC_RUM06_MLP_H_SCALE", "BC_RUM06_MLP_FFN_SCALE"):
                self.assertEqual(mlp.count(guard), 1, guard)
            again = apply_all(load(PKG), root)
            self.assertTrue(all(e.status == "already-applied" for f in again for e in f.results))


if __name__ == "__main__":
    unittest.main()
