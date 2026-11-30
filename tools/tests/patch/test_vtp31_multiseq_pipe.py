"""VTP31 (rad0025): the pipelined prefill over a step of several whole sequences, cut between them.

Card-free. The pinned-source test applies the production serving-core chain up to rad0024 to the pinned Radiance source when a checkout
with that tag is reachable (RADIANCE_SRC, or the workspace's vendor/radiance), and is skipped otherwise.
"""
from __future__ import annotations

import re
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bigcherry.patcher import apply_all
from _vtp_promotion_support import CANDIDATE_COMMIT, assert_promoted_recipe, serving_chain_to, load_patch_files, patched_pinned_source
from test_vtp14_n1_rank_code_selection import radiance_checkout

PATCHES = REPO / "engines/radiance/patches"
PKG = PATCHES / "rad0025_multiseq_pipelined_prefill"


def load(pkg: Path):
    return load_patch_files(pkg.name)


def chain():
    return serving_chain_to(PKG.name)


def batch_size(ctx: str) -> int:
    """The RadBatch size ctx.cpp asserts; its pass key must be reviewed when this changes."""
    (size,) = re.findall(r"sizeof\(RadBatch\) == (\d+),", ctx)
    return int(size)


class MultiseqPipeTests(unittest.TestCase):
    def test_metadata_and_recipe(self):
        assert_promoted_recipe(self, PKG.name)
        with (PKG / "patch.toml").open("rb") as f:
            meta = tomllib.load(f)
        self.assertEqual((meta["order"], meta["state"], meta["kind"]), (25, "validated", "enhancement"))
        self.assertIn("rad0020_vtp14_tp3_pipelined_prefill", meta["requires"])
        names = chain()
        self.assertLess(names.index("rad0020_vtp14_tp3_pipelined_prefill"), names.index(PKG.name))

    def test_cut_is_between_sequences_and_same_on_every_rank(self):
        edits = {e.id: e.text for f in load(PKG) for e in f.edits}
        ready = edits["msp-ready-seqs"]
        # pure prefill only, from the host bounds every rank shares, both pieces at least 64 rows
        self.assertIn('if (batch->n_seq_decode != 0) return serial("decode rows in the step");', ready)
        self.assertIn("const int32_t* hc = batch->cu_seqlens_h;", ready)
        self.assertIn("if (R < 64 || T - R < 64)", ready)
        # each block runs a piece over its sequences' slice of the per-sequence arrays
        self.assertIn("praw(batch->cu_seqlens + s0, RAD_I32, ns + 1)", edits["msp-attn-seqs"])
        self.assertIn("praw2(st_idx ? st_idx + s0 * st_w : nullptr, RAD_I32, ns, st_w)", edits["msp-gdn-seqs"])
        # the hand-off uses the step's cut, not a recomputed half
        self.assertIn("const int64_t R = h.R;", edits["msp-hand-rows"])

    def test_applies_to_pinned_radiance_source(self):
        checkout = radiance_checkout()
        if checkout is None:
            self.skipTest("no pinned radiance checkout; set RADIANCE_SRC")
        with patched_pinned_source(checkout, PKG.name) as root:
            plugin = (root / "arch/qwen35_fp8/qwen35_fp8.cpp").read_text()
            # no piece size is recomputed from T once the cut is chosen
            self.assertEqual(plugin.count("pipe_rows(h.T)"), 0)
            self.assertNotIn("R = pipe_rows(T);\n    ArPieces", plugin)
            gdn = (root / "arch/common/rad_block_gdn_q.h").read_text()
            self.assertEqual(gdn.count("BC_VTP31_MSP_GDN_CLOSE"), 1)
            ctx = (root / "core/runtime/ctx.cpp").read_text()
            # the patch grows RadBatch by its one trailing host pointer, whatever size the pin states
            upstream = subprocess.check_output(
                ["git", "-C", str(checkout), "show", f"{CANDIDATE_COMMIT}:core/runtime/ctx.cpp"], text=True)
            self.assertEqual(batch_size(ctx), batch_size(upstream) + 8)
            abi = (root / "abi/rad_runtime.h").read_text()
            self.assertRegex(abi, r"const int32_t\* cu_seqlens_h;\n\} RadBatch;")
            self.assertIn("B.cu_seqlens_h = s.h_cu;", (root / "core/sched/batch.cpp").read_text())
            self.assertIn("mix(cu_key);", ctx)
            self.assertIn("uint64_t cu_key = 0;", ctx)
            again = apply_all(load(PKG), root)
            self.assertTrue(all(e.status == "already-applied" for f in again for e in f.results))


if __name__ == "__main__":
    unittest.main()
