"""NCK02. Check sparse score allocation against the scheduler's padded table."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _vtp_promotion_support import (
    CANDIDATE_COMMIT,
    apply_all,
    load_patch_files,
    recipe,
    seed_pinned_paths,
)
from test_vtp14_n1_rank_code_selection import radiance_checkout

NAME = "rad0124_nck02_sparse_pitch"


class ScoreTests(unittest.TestCase):
    def test_experiment(self):
        self.assertEqual(recipe()["experiment"]["nck02-pitch"]["patches"], [NAME])
        self.assertNotIn(NAME, recipe()["patch-set"]["serving-core"]["patches"])

    def test_scheduler_bound(self):
        checkout = radiance_checkout()
        if not checkout or not shutil.which("c++"):
            self.skipTest("requires pinned RADIANCE_SRC and C++")
        files = load_patch_files(NAME)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed_pinned_paths(checkout, root, files, CANDIDATE_COMMIT)
            for status in ("applied", "already-applied"):
                results = apply_all(files, root)
                self.assertTrue(
                    all(
                        f.ok and all(e.status == status for e in f.results)
                        for f in results
                    ),
                    results,
                )
            plugin = (root / files[0].path).read_text()
            start = plugin.index("    static int64_t score_columns(")
            body = plugin[start : plugin.index("    static bool fp8_kv_default", start)]
            code = (
                """
#include <algorithm>
#include <cassert>
#include <cstdint>
struct Geom { int64_t max_ctx, max_tok; };
constexpr int64_t kKvBlock = 16, kScoreMaxBytes = 256LL << 20;
"""
                + body
                + """
int main() {
    for (auto ctx : {8191, 8192, 8193, 262144, 1048576}) {
        Geom g{ctx, 2048};
        int64_t cols, rows;
        score_bounds(g, &cols, &rows);
        assert(cols == ((ctx + 15) / 16 + 1) * 16);
        assert(rows > 0 && rows <= g.max_tok);
        assert(rows * cols * 4 <= kScoreMaxBytes);
    }
}
"""
            )
            exe = root / "check"
            subprocess.run(
                ["c++", "-x", "c++", "-", "-o", exe], input=code, text=True, check=True
            )
            subprocess.run([exe], check=True)
