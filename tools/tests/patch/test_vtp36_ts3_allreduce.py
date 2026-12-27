"""VTP36 (rad0032-rad0033): the three-rank two-shot's pieces, fused step and duplex
weights; its second hop written once through the host mailbox.

Card-free. The pinned-source test applies the production serving-core chain up to rad0033 to the pinned Radiance source when a checkout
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
ARCHIVED_TL = PATCHES / "archive/rad0031_ts_timeline"
DX = PATCHES / "rad0032_ts3_duplex"
ONCE = PATCHES / "rad0033_ts3_once"


def load(pkg: Path):
    return load_patch_files(pkg.name)


def chain(last: Path = ONCE):
    return serving_chain_to(last.name)


def texts(pkg: Path):
    return {e.id: e.text for f in load(pkg) for e in f.edits}


class Ts3AllReduceTests(unittest.TestCase):
    def test_metadata_and_recipe(self):
        assert_promoted_recipe(self, DX.name, ONCE.name)
        self.assertTrue((ARCHIVED_TL / "patch.toml").is_file())
        for pkg, order, kind, requires in (
                (DX, 32, "enhancement", ["rad0024_ts3_decode"]),
                (ONCE, 33, "enhancement", ["rad0032_ts3_duplex"])):
            with (pkg / "patch.toml").open("rb") as f:
                meta = tomllib.load(f)
            self.assertEqual((meta["order"], meta["state"], meta["kind"]), (order, "validated", kind))
            self.assertEqual(meta["plan-ids"], ["VTP36"])
            self.assertEqual(meta["requires"], requires)
            self.assertIn("**Plan item:** VTP36", (pkg / "SUMMARY.md").read_text())
        names = chain()
        self.assertNotIn("rad0031_ts_timeline", names)
        for earlier in ("rad0021_vtp14_weighted_twoshot_3rank", "rad0024_ts3_decode"):
            self.assertLess(names.index(earlier), names.index(DX.name))
        self.assertLess(names.index(DX.name), names.index(ONCE.name))

    def test_axes_default_to_the_current_launch(self):
        t = texts(DX)
        for tag in ("ar", "ts4lane", "lane"):
            axes = t[f"ts3p-axes-{tag}"]
            self.assertIn('{ "ts_pieces", kArTsPieces, NELEM(kArTsPieces), 1,', axes)
            self.assertIn('{ "ts_pieces_low", kArTsPiecesLow, NELEM(kArTsPiecesLow), 1,', axes)
            self.assertIn('{ "ts_pieces_low_min", kArTsPiecesLowMin, NELEM(kArTsPiecesLowMin), 0,', axes)
            self.assertIn('{ "ts_duplex", kArTsDuplex, NELEM(kArTsDuplex), 0,', axes)
            self.assertIn('{ "ts_pieces_min", kArTsPiecesMin, NELEM(kArTsPiecesMin), 0,', axes)
            self.assertIn('{ "ts_fuse", kArTsDuplex, NELEM(kArTsDuplex), 0,', axes)
        self.assertIn("kArTsPiecesLow[] = { 1, 2, 4 };", t["ts3p-values"])
        self.assertIn("kArTsPieces[] = { 1, 2, 4, 8, 16 };", t["ts3p-values"])
        self.assertIn("kArTsDuplex[] = { 0, 1 };", t["ts3p-values"])
        launch = t["ts3p-launch"]
        # the duplex table only where the settled weights apply and its shard pair fits the slot
        self.assertIn("if (weights && c.in->shard_wd_ok && RAD_AR_FN(cfg_ar_ts_duplex)(a) != 0 &&", launch)
        self.assertIn("c.in->shard_wd, off) * 16 <= c.in->slot_bytes)", launch)
        # pieces from the instance's piece floor; below it the low axis defaults to one
        self.assertIn("RAD_AR_FN(cfg_ar_ts_pieces_min)(a) > 0 ? RAD_AR_FN(cfg_ar_ts_pieces_min)(a) : (long)in->pieces_min;", launch)
        self.assertIn("c.numel >= ts_floor ? (long)RAD_AR_FN(cfg_ar_ts_pieces)(a) : ts_low;", launch)
        self.assertIn("c.numel >= (long)RAD_AR_FN(cfg_ar_ts_pieces_low_min)(a) ? (long)RAD_AR_FN(cfg_ar_ts_pieces_low)(a) : 1L;", launch)
        self.assertIn("kArTsPiecesMin[] = { 0, 524288, 1048576, 2097152, 4194304, 8388608 };", t["ts3p-values"])
        # rad0021's wrapper stays one piece; the new one hands the count and the fused step to the shared launcher
        self.assertIn("                       pieces, 0L, 0L, false, fuse);", t["ts3p-wrapper"])
        # the fused step: only a step that both sends and assembles, only when asked; else upstream's three calls
        self.assertIn("const long ts_fuse = (ts_pieces > 2 && RAD_AR_FN(cfg_ar_ts_fuse)(a) != 0) ? 1L : 0L;", launch)
        step = t["ts3p-kstep"]
        self.assertIn("if (ts_fuse && j > 0 && j + 1 < pieces) {", step)
        self.assertIn("        if (j + 1 < pieces) push1(j + 1);\n        reduce2(j);\n        if (j > 0) assemble(j - 1);", step)
        # one load from the exchange and one store to it per pass, then the two tails
        helper = t["ts3p-khelper"]
        self.assertIn("const int4 vin = s_b[kb];\n    d_peer[ka] = s_in[ka];\n    d_out[kb] = vin;", helper)
        self.assertIn("for (; ka < la; ka += nt) d_peer[ka] = s_in[ka];", helper)
        self.assertIn("for (; kb < lb; kb += nt) d_out[kb] = s_b[kb];", helper)
        # no model, card or world constant beyond the three-rank row this serves
        self.assertIn("RAD_AR_FN(ar_weights_duplex)(gbs, world, wd)", t["ts3p-settle"])
        self.assertNotIn("64,64,0", t["ts3p-settle"])

    def test_write_once_is_host_mailbox_only_and_off_by_default(self):
        t = texts(ONCE)
        for tag in ("ar", "ts4lane", "lane"):
            self.assertIn('{ "ts_once", kArTsDuplex, NELEM(kArTsDuplex), 0,', t[f"ts3o-axis-{tag}"])
        self.assertIn("const long ts_once = (in->host && RAD_AR_FN(cfg_ar_ts_once)(a) != 0) ? 1L : 0L;", t["ts3o-entry"])
        # the kernel gets the rank's own scratch only when asked; null keeps upstream's copy per peer
        self.assertIn("ts_once ? (int4*)my_scratch : nullptr", t["ts3o-launch-arg"])
        self.assertIn("const bool ts_once = ts_self != nullptr;", t["ts3o-kself"])
        # the writer's own slot in its own scratch; the reader takes the owner's scratch at the same slot index
        self.assertIn("ts_self + ((size_t)parity * WS + rank) * (size_t)slot_stride16 + sh_max;", t["ts3o-kself"])
        # never a pointer derived from the restrict my_base: that made every fold load wait for pending stores
        self.assertNotIn("const_cast", t["ts3o-kself"])
        # the once form is a loop of its own, chosen outside it; the upstream loop keeps its text
        self.assertIn("if (ts_once) reduce2_once(j);\n    else reduce2(j);", t["ts3o-kstore"])
        self.assertEqual(t["ts3o-kstore"].count("ts_self_b[k] = o;"), 1)
        self.assertIn("(ts_once ? (const int4*)peers.scratch[p] : my_base) +", t["ts3o-kload"])
        self.assertIn("((size_t)parity * WS + owner) * (size_t)slot_stride16 + sh_max;", t["ts3o-kload"])
        # off, the per-peer copies are the upstream stores
        self.assertIn("for (int p = 0; p < NPEERS; ++p) pa[p][sh_max + k] = o;  // region B", t["ts3o-kstore"])

    def test_guards_are_unique_and_not_prefixes(self):
        mine = [e.guard for pkg in (DX, ONCE) for f in load(pkg) for e in f.edits]
        self.assertEqual(len(mine), len(set(mine)))
        for a in mine:
            for b in mine:
                self.assertFalse(a != b and b.startswith(a), (a, b))
        others = [e.guard for name in chain(ONCE) if name not in (DX.name, ONCE.name) for f in load(PATCHES / name) for e in f.edits]
        for a in mine:
            for b in others:
                self.assertFalse(a == b or a.startswith(b) or b.startswith(a), (a, b))

    def test_applies_to_pinned_radiance_source(self):
        checkout = radiance_checkout()
        if checkout is None:
            self.skipTest("no pinned radiance checkout; set RADIANCE_SRC")
        with patched_pinned_source(checkout, ONCE.name) as root:
            for f in load(ONCE):
                text = (root / f.path).read_text()
                for e in f.edits:
                    self.assertIn(e.text, text, e.id)
            kernel = (root / "libr4d/r4d_ar_twoshot_Nrank_exact.hip").read_text()
            entry = (root / "kernelcommon/rad_ar_entry.h").read_text()
            rows = (root / "libr4d/r4d_rows.cpp").read_text()
            # the kernel signature and launch no longer carry the diagnostic ring
            self.assertEqual(kernel.count("long long* tl_all, int ts_fuse,"), 1)
            self.assertEqual(kernel.count("pieces_arg, tl_all, ts_fuse, ts_self\n"), 1)
            self.assertEqual(kernel.count("(long long*)timeline, tlring"), 0)
            self.assertNotIn("BC_VTP36_TSTL_", kernel)
            # the split form keeps upstream's reduce; the lockstep form's two branches take the chooser
            self.assertEqual(kernel.count("ts_reduce(j);"), 2)
            self.assertEqual(kernel.count("      reduce2(j);\n"), 1)
            self.assertEqual(kernel.count("pieces, 0L, 0L, false, fuse, once"), 1)
            # both readers of a peer's reduced shard take the owner's scratch under the once form
            self.assertEqual(kernel.count("(ts_once ? (const int4*)peers.scratch[p] : my_base) +"), 2)
            for guard in ("BC_VTP36_TS3P_KSTEP", "BC_VTP36_TS3P_KFUSED",
                          "BC_VTP36_TS3P_KHELPER", "BC_VTP36_TS3O_KSTEP", "BC_VTP36_TS3O_KSTORE", "BC_VTP36_TS3O_KLOAD",
                          "BC_VTP36_TS3O_KFUSED"):
                self.assertEqual(kernel.count(guard), 1, guard)
            # rad0021's wrapper is kept (its launch stays one piece); the entry calls the pieced one
            self.assertEqual(kernel.count("void r4d_ar_twoshot_3rank_exact_w("), 1)
            self.assertEqual(kernel.count("void r4d_ar_twoshot_3rank_exact_wp("), 1)
            self.assertEqual(entry.count("RAD_AR_FN(ar_twoshot_3rank_exact_wp)(weights, ts_pieces, ts_fuse, ts_once,"), 1)
            self.assertNotIn("RAD_AR_FN(ar_twoshot_3rank_exact_w)(weights,", entry)
            # every all-reduce tunable table that declares ts_min declares all three-rank axes
            self.assertEqual(rows.count('{ "ts_pieces",'), rows.count('{ "ts_min",'))
            for axis in ("ts_pieces_low", "ts_pieces_low_min", "ts_pieces_min", "ts_fuse", "ts_duplex", "ts_once"):
                self.assertEqual(rows.count('{ "%s",' % axis), rows.count('{ "ts_min",'), axis)
            for pkg in (DX, ONCE):
                again = apply_all(load(pkg), root)
                self.assertTrue(all(e.status == "already-applied" for f in again for e in f.results))


if __name__ == "__main__":
    unittest.main()
