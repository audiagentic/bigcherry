"""The owned W4 Gemv row maps its linear block id to (row, column tile) with the row slowest, so the blocks of routed rows dispatch before any block of an
unrouted row. The map must be a bijection onto the grid the launcher sizes (every (row, tile) is computed once: outputs unchanged), and a pass sized above the
step's live rows must find all its live blocks ahead of all its dead ones. The kernel text must keep the map; the arithmetic is the contract test's."""
import unittest

from bigcherry.core import paths

HEADER = paths.REPO_ROOT / "engines" / "radiance" / "components" / "kernel-shared" / "w4" / "moe_w4_gemv_rows.h"


def block(bx, by, gx, gy):
    lin = by * gx + bx
    r = lin // gy
    return r, lin - r * gy


class BlockOrder(unittest.TestCase):
    def test_map_is_a_bijection_onto_row_and_tile(self):
        for gx, gy in ((80, 20), (80, 40), (8, 1), (1, 40), (16, 3), (7, 5)):
            seen = {block(bx, by, gx, gy) for by in range(gy) for bx in range(gx)}
            self.assertEqual(seen, {(r, t) for r in range(gx) for t in range(gy)})

    def test_live_rows_dispatch_first(self):
        for gx, gy in ((80, 20), (80, 40), (8, 5)):
            order = [block(lin % gx, lin // gx, gx, gy) for lin in range(gx * gy)]
            for live in range(gx + 1):
                boundary = live * gy
                self.assertTrue(all(r < live for r, _ in order[:boundary]))
                self.assertTrue(all(r >= live for r, _ in order[boundary:]))

    def test_kernel_keeps_the_map(self):
        text = HEADER.read_text(encoding="utf-8")
        body = text.split("void lane_moe_rows_w4_gemv(", 1)[1].split("\n}", 1)[0]
        self.assertRegex(body, r"lin = blockIdx\.y \* gridDim\.x \+ blockIdx\.x, tiles = gridDim\.y")
        self.assertRegex(body, r"r = lin / tiles, tile = lin - r \* tiles")
        dead = body.index("if (r >= (uint32_t)off[n_expert])")
        self.assertLess(dead, body.index("sorted[r]"))
        self.assertLess(dead, body.index("__syncthreads()"))
        self.assertIn("n_base = tile * kRowsGemvTile", body)
        self.assertNotIn("blockIdx.y * kRowsGemvTile", body)
        self.assertNotRegex(body, r"const uint32_t r = blockIdx\.x")


if __name__ == "__main__":
    unittest.main()
