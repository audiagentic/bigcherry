"""NCK02. Check sparse score allocation against the scheduler's full-group pitch cap."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _vtp_promotion_support import CANDIDATE_COMMIT
from test_vtp14_n1_rank_code_selection import radiance_checkout


class ScoreTests(unittest.TestCase):
    def test_pinned_source(self):
        source = radiance_checkout()
        if not source or not shutil.which("c++"):
            self.skipTest("requires pinned RADIANCE_SRC and C++")

        def read(path):
            return subprocess.check_output(
                ["git", "-C", str(source), "show", f"{CANDIDATE_COMMIT}:{path}"], text=True
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plugin = read("arch/mistrallarge5/rad_block_sdsa.h")
            batch = read("core/sched/batch.cpp")
            begin = batch.index("const int64_t context_blocks =", batch.index("if (kvgeom_.g[gi].kind == RAD_KV_FULL)"))
            cap = batch[begin:batch.index("}", begin)]
            start = plugin.index("    static int64_t plane_rows(")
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
int64_t full_pitch(int64_t max_ctx_, int64_t bs, int64_t pitch) {
""" + cap + """
    return pitch;
}
int main() {
    for (auto ctx : {8191, 8192, 8193, 262143, 262144, 262145, 1048575, 1048576}) {
        Geom g{ctx, 2048};
        int64_t cols, rows;
        score_bounds(g, &cols, &rows);
        assert(cols == (ctx + 15) / 16 * 16);
        const auto blocks = cols / 16;
        assert(full_pitch(ctx, 16, blocks + 1) * 16 == cols);
        assert(full_pitch(ctx, 16, blocks - 1) == blocks - 1);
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
