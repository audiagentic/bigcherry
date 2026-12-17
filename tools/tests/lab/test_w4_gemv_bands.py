"""w4_gemv_bands.py: the Gemv form's per-architecture bands are derived from the harness tables, and the header is what they derive."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools" / "lab" / "radiance"))

import w4_gemv_bands as bands


def _table(rows, stock=False):
    """A harness run with one GU and one DN table; rows are (M, row_us, gemv_us, gemv_equal, stock_us)."""
    out = []
    for cls in ("GU", "DN"):
        out.append(f"{cls} experts=128 top_k=8 N=1024 K=2048 (us per call, median of 12 batches x 50)")
        out.append("M    routed      A us     A2 us    row us    row/A     A2/A equal     rel_l2    max_abs")
        for m, row, gemv, eq, st in rows:
            line = (f"{m:<3d} {m * 8:7d} {gemv + 1:9.2f} {gemv + 1:9.2f} {row:9.2f}    1.000    1.000    no  1.0e-05  1.0e-04"
                    f"   gemv {gemv:9.2f}    1.000 {'yes' if eq else 'NO'}")
            if stock:
                line += f"   stock {st:9.2f}    1.000    no 1.0e-05" if st is not None else "   stock refused"
            out.append(line)
    return "\n".join(out) + "\n"


class DerivationTests(unittest.TestCase):
    def rows(self, text):
        return bands.parse_run(text)

    def test_band_is_the_run_of_measured_m_where_gemv_wins(self):
        run = self.rows(_table([(1, 60, 30, True, None), (2, 70, 40, True, None), (4, 80, 79, True, None), (8, 80, 90, True, None)]))
        self.assertEqual(bands.band(run["GU"], ["row"], "t"), (1, 4))

    def test_the_longest_run_wins_and_a_hole_ends_a_run(self):
        run = self.rows(_table([(1, 10, 20, True, None), (2, 50, 40, True, None), (4, 50, 40, True, None), (8, 50, 60, True, None),
                                (9, 50, 40, True, None)]))
        self.assertEqual(bands.band(run["GU"], ["row"], "t"), (2, 4))

    def test_no_win_is_the_empty_band(self):
        run = self.rows(_table([(1, 10, 20, True, None), (2, 10, 20, True, None)]))
        self.assertEqual(bands.band(run["DN"], ["row"], "t"), (1, 0))

    def test_stock_arm_decides_when_named(self):
        run = self.rows(_table([(1, 99, 30, True, 20), (2, 99, 30, True, 40), (4, 99, 30, True, 40)], stock=True))
        self.assertEqual(bands.band(run["GU"], ["stock"], "t"), (2, 4))
        self.assertEqual(bands.band(run["GU"], ["row", "stock"], "t"), (2, 4))

    def test_a_not_equal_gemv_arm_is_an_error(self):
        run = self.rows(_table([(1, 60, 30, False, None)]))
        with self.assertRaises(bands.BandError):
            bands.band(run["GU"], ["row"], "t")

    def test_a_refused_stock_arm_is_an_error_when_it_is_the_comparison(self):
        run = self.rows(_table([(1, 60, 30, True, None)], stock=True))
        with self.assertRaises(bands.BandError):
            bands.band(run["GU"], ["stock"], "t")

    def test_render_names_each_arch_and_its_bands(self):
        text = bands.render([("gfx9999", (3, 7), (1, 0), "x.txt")])
        self.assertIn('{"gfx9999", {3, 7}, {1, 0}},', text)
        self.assertIn("bands_for", text)


class CheckedInTests(unittest.TestCase):
    def test_timing_harnesses_use_the_production_selector(self):
        for harness in ("w4_small_rows_ab.hip", "gemv-rows-bench.hip"):
            with self.subTest(harness=harness):
                source = (bands.HERE / harness).read_text()
                self.assertIn("select_rows_gemv<TOKEN>(n, n, k, k)", source)
                self.assertIn("kRowsGemvThreads", source)
                self.assertIn("kRowsGemvTile", source)
                self.assertNotIn("hipLaunchKernelGGL((r3_moe_gpu::lane_moe_rows_w4_gemv", source)

    def test_header_is_what_the_recorded_runs_derive(self):
        self.assertEqual(bands.main(["--check"]), 0)

    def test_every_recorded_arch_has_a_band_pair(self):
        for arch, gu, dn, _ in bands.derive(bands.DEFAULT_SPEC):
            self.assertTrue(arch.startswith("gfx"))
            self.assertLessEqual(gu[0], max(gu[1], 1))
            self.assertLessEqual(dn[0], max(dn[1], 1))


if __name__ == "__main__":
    unittest.main()
