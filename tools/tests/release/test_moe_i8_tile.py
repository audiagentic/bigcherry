"""The tiled stored form of moe_gemm_i8a8_bc's expert codes (libr3d-bc/moe_i8_tile.h): the address function is a bijection onto the same bytes, a K pass of a
tile's rows is one contiguous run, and the kernel's own blocks (native/r4d_moe.hip.rw) read the header, not constants typed beside it."""
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from bigcherry.core import paths

try:
    from . import libr4d_rows as lr
except ImportError:
    import libr4d_rows as lr

BC = paths.REPO_ROOT / "engines" / "radiance" / "components" / "libr3d-bc"

PROGRAM = r'''
#include <cstdio>
#include <vector>
#include "moe_i8_tile.h"
using namespace bc_i8_tile;
static int check(uint32_t N, uint32_t K) {
    std::vector<int> seen((size_t)N * K, 0);
    for (uint32_t r = 0; r < N; ++r)
        for (uint32_t c = 0; c < K; ++c) {
            const size_t o = offset(r, c, K);
            if (o >= seen.size() || seen[o]++) return 1;                     // out of range or hit twice
            if (c % kTilePassBytes && o != offset(r, c - 1, K) + 1) return 2;  // a row's pass bytes are consecutive
        }
    // one pass of a column tile: kTileRows rows x kTilePassBytes bytes, one run
    for (uint32_t r0 = 0; r0 < N; r0 += kTileRows)
        for (uint32_t k0 = 0; k0 < K; k0 += kTilePassBytes) {
            const size_t base = offset(r0, k0, K);
            for (uint32_t r = 0; r < kTileRows; ++r)
                if (offset(r0 + r, k0, K) != base + (size_t)r * kTilePassBytes) return 3;
            // the passes of a block's K are consecutive tiles
            if (k0 + kTilePassBytes < K && offset(r0, k0 + kTilePassBytes, K) != base + kTileBytes) return 4;
        }
    return 0;
}
int main() {
    const uint32_t shapes[][2] = {{1024, 2048}, {2048, 512}, {64, 128}, {256, 384}};
    for (auto& s : shapes) { const int rc = check(s[0], s[1]); if (rc) { std::printf("shape %u x %u: %d\n", s[0], s[1], rc); return 1; } }
    std::puts("ok");
    return 0;
}
'''


# The layout hook on its own: libr4d's is stubbed to pass the codes operand on, and only the shape is judged.
GEOMETRY = r'''
#include <cstdint>
#include <cstdio>
#include "moe_i8_tile_layout.cpp"
extern "C" int r4d_rad_layout_moe_i8(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*) {
    return RAD_E_UNSUPPORTED;
}
int main() {
    const auto plane = [](int64_t N, int64_t K) {
        RadTensor t{};
        t.rank = 2;
        t.shape[0] = N;
        t.shape[1] = K;
        RadLayout out{};
        return bc_rad_layout_moe_i8_tile(nullptr, 0, 2, nullptr, nullptr, &t, 1, &out);
    };
    const int64_t wide = int64_t(1) << 32;   // offset() takes 32-bit rows and columns
    std::printf("%d %d %d %d\n", plane(64, 128) == RAD_OK, plane(64, wide) == RAD_E_SHAPE, plane(wide, 128) == RAD_E_SHAPE,
                plane(int64_t(1) << 62, int64_t(1) << 31) == RAD_E_SHAPE);
    return 0;
}
'''


class TiledExpertForm(unittest.TestCase):
    def test_dimensions_past_the_address_function_are_refused(self):
        src_root = lr.source()
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "g.cpp"
            src.write_text(GEOMETRY, encoding="utf-8")
            built = subprocess.run([lr.host_cxx(), "-std=c++17", f"-I{BC}", f"-I{BC / 'moe'}", f"-I{src_root / 'abi'}",
                                    f"-I{src_root / 'libr4d'}", str(src), "-o", str(Path(td) / "g")], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            ran = subprocess.run([str(Path(td) / "g")], capture_output=True, text=True)
            self.assertEqual(ran.stdout.strip(), "1 1 1 1", ran.stdout + ran.stderr)

    def test_the_address_function_is_a_bijection_with_contiguous_passes(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "t.cpp"
            src.write_text(PROGRAM, encoding="utf-8")
            built = subprocess.run([lr.host_cxx(), "-std=c++17", f"-I{BC}", str(src), "-o", str(Path(td) / "t")], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            ran = subprocess.run([str(Path(td) / "t")], capture_output=True, text=True)
            self.assertEqual((ran.returncode, ran.stdout.strip()), (0, "ok"), ran.stdout)

    def test_the_kernel_blocks_and_the_hooks_use_the_header(self):
        rw = (BC / "native" / "r4d_moe.hip.rw").read_text(encoding="utf-8")
        self.assertIn('#include "moe_i8_tile.h"', rw)
        self.assertEqual(len(re.findall(r"bc_i8_tile::is_tiled<I8, FN, FK>\(\)", rw)), 3, "the three int8 weight loads")
        self.assertEqual(len(re.findall(r"bc_i8_tile::offset\(", rw)), 3)
        hooks = (BC / "moe/moe_i8_tile_layout.cpp").read_text(encoding="utf-8")
        for literal in ("64", "128"):
            self.assertNotRegex(re.sub(r"//.*", "", hooks), rf"\b{literal}\b", f"{literal} typed beside the header's tile constants")

    def test_the_row_uses_the_tiled_hooks_only(self):
        rows = (BC / "moe/moe_w4i8_rows.cpp").read_text(encoding="utf-8")
        self.assertNotIn("r4d_rad_layout_moe_i8,", rows)
        for hook in ("bc_rad_layout_moe_i8_tile", "bc_rad_relayout_moe_i8_tile", "bc_rad_unrelayout_moe_i8_tile"):
            self.assertIn(hook, rows)


if __name__ == "__main__":
    unittest.main()
