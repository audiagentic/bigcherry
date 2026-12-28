"""The exchange libraries' block rules (kernel-shared/exchange/*.rw) on upstream's untouched source.

Card-free. Needs a Radiance checkout with the pinned commit (RADIANCE_SRC or the workspace's vendor/radiance).
"""
from __future__ import annotations

import os
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "tools"), str(Path(__file__).resolve().parent)]
from _vtp_promotion_support import CANDIDATE_COMMIT, PATCHES, load_patch_files, recipe
from test_vtp14_n1_rank_code_selection import radiance_checkout
from tools.tests.release import exchange_source

MOVED = ("rad0021_vtp14_weighted_twoshot_3rank", "rad0024_ts3_decode", "rad0032_ts3_duplex", "rad0033_ts3_once")


class PatchesAreGone(unittest.TestCase):
    def test_the_moved_patches_are_archived_and_in_no_recipe(self):
        used = {p for group in recipe()["patch-set"].values() for p in group["patches"]}
        for name in MOVED:
            self.assertTrue((PATCHES / "archive" / name / "patch.toml").is_file(), name)
            self.assertNotIn(name, used)

    def test_no_production_patch_edits_an_exchange_file(self):
        core = recipe()["patch-set"]["serving-core"]["patches"]
        for name in core:
            for item in load_patch_files(name):
                self.assertFalse(item.path.startswith("libr4d/r4d_ar_") or item.path == "kernelcommon/rad_ar_entry.h",
                                 f"{name} edits {item.path}")

    def test_both_cards_take_the_same_rules(self):
        directives = [[line for line in (exchange_source.PLUGIN / name).read_text().splitlines()
                       if line.startswith(("# shared-native: ", "# also-source: "))]
                      for name in ("rewrites.txt", "rewrites-gfx12.txt")]
        self.assertEqual(directives[0], directives[1])
        self.assertEqual(len(directives[0]), 2)


class GeneratedSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        checkout = radiance_checkout()
        if checkout is None:
            raise unittest.SkipTest("no pinned radiance checkout; set RADIANCE_SRC")
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as temp:
            source = exchange_source.pinned(checkout, CANDIDATE_COMMIT, Path(temp))
            cls.upstream = (source / "kernelcommon/rad_ar_entry.h").read_text()
            cls.texts = exchange_source.generated(source)
            cls.gfx11 = exchange_source.generated(source, "rewrites.txt")
        cls.entry = cls.texts["rad_ar_entry.h"]
        cls.kernel = cls.texts["r4d_ar_twoshot_Nrank_exact.hip"]

    def test_the_unit_finds_the_generated_header_beside_it(self):
        self.assertIn('#include "rad_ar_entry.h"', self.texts["r4d_ar_entry.hip"])
        self.assertNotEqual(self.entry, self.upstream)

    def test_the_cards_differ_only_in_the_store_wait(self):
        old = 'asm volatile("s_wait_storecnt 0x0" ::: "memory")'
        new = 'asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory")'
        self.assertEqual({n: t.replace(old, new) for n, t in self.texts.items()}, self.gfx11)

    def test_ranks_meet_in_the_engines_slot(self):
        for once in ('#include "share.h"', "bc_ar_shared_rv<Rendezvous>(group)", "return bc_ar_rv_wait(rv, lk, e, world, bit);",
                     "bc_ar_before_publish(rv, in, dev, free_allocs)", "bc_ar_build_failed(rv_for(k.group), in, rc, free_allocs)"):
            self.assertEqual(self.entry.count(once), 1, once)

    def test_link_weights_at_three_ranks(self):
        self.assertIn("if (world == 8 || world == 3)", self.entry)
        self.assertIn("(long)cap_numel * in->esize / 16, world, in->shard_w);", self.entry)
        # the duplex table only where the settled weights apply and its shard pair fits the slot
        self.assertIn("if (weights && c.in->shard_wd_ok && RAD_AR_FN(cfg_ar_ts_duplex)(a) != 0 &&", self.entry)
        self.assertIn("c.in->shard_wd, off) * 16 <= c.in->coded3.plain_bytes)", self.entry)

    def test_decode_messages_go_to_the_two_shot(self):
        # only a host mailbox with settled weights, only from ts_min, and 0 turns it off
        self.assertIn("if (in->host && in->shard_weighted) {", self.entry)
        self.assertIn("if (ts_min > 0 && c.numel >= ts_min) {", self.entry)
        # a shape or slot the two-shot refuses falls through to the one-shot; its own row keeps the weights' floor
        self.assertIn("if (rc2 != RAD_E_SHAPE && rc2 != RAD_E_SCRATCH) return rc2;", self.entry)
        self.assertIn("return ts3_exact(a, s, false);", self.entry)
        declared = "static int ts3_exact(const RadArgs* a, RadStream s, bool any_size)"
        self.assertLess(self.entry.index(declared + ";"), self.entry.index("ts3_exact(a, s, true)"))
        self.assertEqual(self.entry.count(declared + " {"), 1)

    def test_pieces_and_the_joined_step(self):
        self.assertEqual(self.entry.count("RAD_AR_FN(ar_twoshot_3rank_exact_wp)(weights, ts_pieces, ts_fuse, ts_once,"), 1)
        self.assertEqual(self.kernel.count("void r4d_ar_twoshot_3rank_exact_wp("), 1)
        self.assertIn("if (ts_fuse && j > 0 && j + 1 < pieces) {", self.kernel)
        self.assertIn("const int4 vin = s_b[kb];\n    d_peer[ka] = s_in[ka];\n    d_out[kb] = vin;", self.kernel)
        self.assertEqual(self.kernel.count("ts_reduce(j);"), 2)

    def test_write_once_is_for_the_host_mailbox(self):
        self.assertIn("const long ts_once = (in->host && RAD_AR_FN(cfg_ar_ts_once)(a) != 0) ? 1L : 0L;", self.entry)
        self.assertEqual(self.kernel.count("ts_once ? (int4*)my_scratch : nullptr"), 2)
        self.assertEqual(self.kernel.count("(ts_once ? (const int4*)peers.scratch[p] : my_base) +"), 2)
        # upstream's loop keeps its text, and no pointer is derived from the restrict my_base (that made every fold load wait)
        self.assertIn("for (int p = 0; p < NPEERS; ++p) pa[p][sh_max + k] = o;  // region B", self.kernel)
        self.assertNotIn("const_cast", self.kernel)

    def test_the_coded_exchange_is_included_once(self):
        self.assertEqual(self.entry.count('#include "coded3.h"'), 1)
        self.assertEqual(self.kernel.count('#include "coded3.inc"'), 1)


if __name__ == "__main__":
    unittest.main()
