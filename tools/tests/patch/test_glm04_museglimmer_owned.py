"""GLM04 (rad0121): museglimmer honours --tp-ownership; the DFlash2 drafter follows a copied KV head.

Card-free. Applies the serving chain, rad0120 and rad0121 to the pinned Radiance source (set RADIANCE_SRC when the checkout is
not found), then compiles the patched ownership block of geom_from and the split block of drafter_geom around a minimal Geom.
"""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _vtp_promotion_support import CANDIDATE_COMMIT, apply_all, load_patch_files, recipe as read_recipe
from test_vtp14_n1_rank_code_selection import radiance_checkout

PARENT, NAME = "rad0120_glm03_kvfirst", "rad0121_glm04_museglimmer_owned"
SPEC = "kv=1,1,1;kvfirst=0,0,1;q=8,8,16;ffn=7424,7424,5120"

HARNESS = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
enum { MAX_RANKS = 8, RAD_OK = 0, RAD_E_INVAL = -1, RAD_E_SHAPE = -2, RAD_E_UNSUPPORTED = -3 };
struct Geom {
    int world = 1, rank = 0, attn_world = 1, attn_rank = 0;
    bool attn_zero = false, tp_owned_ok = true, tp_owned = false, kv_copied = false;
    bool nck_owned_ok = false;
    int64_t own_shared = 0, own_shared_lo = 0, own_shared_all = 0;
    int64_t n_head = 0, n_head_kv = 0, n_head_all = 0, n_head_kv_all = 0, head_dim = 128, kv_off = 0;
    int64_t n_ff = 0, n_ff_all = 0, n_vocab = 0, n_vocab_all = 0, vocab_off = 0;
    int64_t own_q_lo = 0, own_kv_lo = 0, own_ff_lo = 0;
    int64_t own_gdn_k_lo = 0, own_gdn_v_lo = 0, own_gdn_k = 0, own_gdn_v = 0, own_gdn_k_all = 0, own_gdn_v_all = 0;
    int64_t own_kv_split[MAX_RANKS] = {}, own_ff_split[MAX_RANKS] = {}, own_kv_first[MAX_RANKS] = {}, own_q_split[MAX_RANKS] = {};
};
struct Ctx { const char* tp_ownership; const char* calib_dir; };
static int64_t shard_extent(int64_t n, int w, int r) { return n / w + (r < n %% w ? 1 : 0); }
static int64_t shard_begin(int64_t n, int w, int r) { return (n / w) * r + (r < n %% w ? r : n %% w); }
%s
static int owned(Geom& g, const Ctx* c) {
%s
    return 1;
}
static int drafter(Geom& dg, const Geom& target) {
    const char* what = "DFlash2";
    (void)what;
%s
    return RAD_OK;
}
int main(int argc, char** argv) {
    /* argv: spec draft_heads draft_kv_heads draft_ffn */
    for (int r = 0; r < 3; ++r) {
        Geom g;
        g.world = 3; g.rank = r; g.n_head_all = 32; g.n_head_kv_all = 2; g.n_ff_all = 19968; g.n_vocab_all = 202048;
        Ctx c{ argv[1], nullptr };
        if (owned(g, &c) != RAD_OK) { std::printf("target refused\n"); return 0; }
        Geom d = g;
        d.n_head_all = std::atoll(argv[2]); d.n_head_kv_all = std::atoll(argv[3]); d.n_ff_all = std::atoll(argv[4]);
        d.n_head = d.n_head_all; d.n_head_kv = d.n_head_kv_all;
        if (drafter(d, g) != RAD_OK) { std::printf("drafter refused\n"); return 0; }
        std::printf("q=%%lld@%%lld kv=%%lld@%%lld ff=%%lld@%%lld\n", (long long)d.n_head, (long long)d.own_q_lo,
                    (long long)d.n_head_kv, (long long)d.own_kv_lo, (long long)d.n_ff, (long long)d.own_ff_lo);
    }
}
"""


class MuseGlimmerOwnershipTests(unittest.TestCase):
    def test_metadata_and_experiment(self):
        with (REPO / "engines/radiance/patches" / NAME / "patch.toml").open("rb") as f:
            meta = tomllib.load(f)
        with (REPO / "engines/radiance/recipes.toml").open("rb") as f:
            recipe = tomllib.load(f)
        self.assertEqual((meta["order"], meta["state"]), (121, "validated"))
        self.assertIn(PARENT, meta["requires"])
        self.assertEqual(recipe["experiment"]["glm04-museglimmer"]["patches"], [])
        self.assertIn(NAME, recipe["patch-set"]["serving-core"]["patches"])
        # rank-consistent block drafts: gfx1100 and gfx1201 round the selector's scores differently
        self.assertTrue(any(p.startswith("rad0028") for p in recipe["patch-set"]["serving-core"]["patches"]))

    def test_applies_and_the_geometry_and_drafter_split(self):
        checkout, cxx = radiance_checkout(), shutil.which("g++") or shutil.which("clang++")
        if checkout is None or cxx is None:
            self.skipTest("needs the pinned Radiance checkout (RADIANCE_SRC) and a C++ compiler")
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as temp:
            root = Path(temp)
            tar = subprocess.run(["git", "-C", str(checkout), "archive", "--format=tar", CANDIDATE_COMMIT], check=True,
                                 capture_output=True).stdout
            with tarfile.open(fileobj=io.BytesIO(tar)) as archive:
                archive.extractall(root, filter="data")
            for name in read_recipe()["patch-set"]["serving-core"]["patches"]:
                done = apply_all(load_patch_files(name), root)
                self.assertTrue(all(f.ok for f in done), (name, done))
            mine = load_patch_files(NAME)
            again = apply_all(mine, root)
            self.assertTrue(all(f.ok and all(e.status == "already-applied" for e in f.results) for f in again), again)

            plugin = (root / "arch/museglimmer/museglimmer.cpp").read_text()
            for guard in ("OPTIN", "IQ8R", "RANGES", "INPUTS", "MIXED", "PLAIN */", "PLAIN_O", "OPROJ", "VOCAB", "DFLASH1"):
                self.assertIn(f"BC_GLM04_{guard}", plugin)
            self.assertIn("x.is_kv ? kv_lo : own_q0, x.is_kv ? kv_hi : own_q1", plugin)
            self.assertIn("ff_lo = g.own_ff_lo;", plugin)
            self.assertIn("{g.n_ff, g.n_ff}, ff_lo, ff_hi", plugin)
            self.assertIn("lay.ldown.w, ff_lo, ff_hi", plugin)
            arch = (root / "arch/common/rad_arch.h").read_text()
            helpers = arch[arch.index("inline bool bc_own_spec_ok"):arch.index("/* BC_VTP14_N2_LINEAR_HEADS")]
            start = arch.index("    /* BC_VTP14_N2_GEOM_OWNED")
            block = arch[start:arch.index("    int s;\n    /* The attention world", start)]
            start = arch.index("        const int W = dg.world, r = dg.rank;")
            end = "        dg.own_ff_lo = ff_lo;\n"
            split = arch[start:arch.index(end, start) + len(end)]
            src, exe = root / "own.cpp", root / "own"
            src.write_text(HARNESS % (helpers, block, split))
            built = subprocess.run([cxx, "-std=c++17", "-O0", "-o", str(exe), str(src)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr[-4000:])

            def run(spec, heads=32, kv=8, ffn=19968):
                got = subprocess.run([str(exe), spec, str(heads), str(kv), str(ffn)], capture_output=True, text=True, timeout=10)
                return got.stdout.splitlines()

            # the container's drafter: 32 query / 8 KV heads, 19,968 FFN rows. Query split 8:8:16, local GQA 4, no copies.
            self.assertEqual(run(SPEC), [
                "q=8@0 kv=2@0 ff=7424@0",
                "q=8@8 kv=2@2 ff=7424@7424",
                "q=16@16 kv=4@4 ff=5120@14848",
            ])
            # a drafter FFN of another width follows the target's proportions in whole 256-row blocks, the last rank the rest
            rows = [int(line.split("ff=")[1].split("@")[0]) for line in run(SPEC, ffn=8192)]
            self.assertEqual(sum(rows), 8192)
            self.assertTrue(all(n > 0 and n % 256 == 0 for n in rows), rows)
            # a drafter whose query heads do not follow the split in whole KV groups is refused, not rounded
            self.assertEqual(run(SPEC, heads=16, kv=2), ["drafter refused"])


if __name__ == "__main__":
    unittest.main()
