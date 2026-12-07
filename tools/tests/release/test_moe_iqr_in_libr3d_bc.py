"""RCS29 S07: the routed-experts IQR rows are served by libr3d-bc from libr4d's unit unchanged; its run-map helpers come from upstream libr3d."""
import unittest

from bigcherry.core import paths

BC = paths.REPO_ROOT / "engines" / "radiance" / "components" / "libr3d-bc"


class MoeIqrRows(unittest.TestCase):
    def test_rows_registered(self):
        rows = (BC / "moe_iqr_rows.cpp").read_text(encoding="utf-8")
        for name in ("moe_gemm_iqr_bc", "moe_gemm_iqr_mod4_bc", "r4d_rad_moe_gemm_iqr_scratch"):
            self.assertIn(name, rows)
        reg = (BC / "registry.cpp").read_text(encoding="utf-8")
        self.assertIn("bc_moe_iqr_owns(k) ? 2", reg)  # libr4d lists both rows in kChained
        self.assertIn("bc_moe_iqr_owns(k)", reg)

    def test_unit_and_helpers_are_unchanged_sources(self):
        cm = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("r4d_moe_iqr.hip", cm)
        self.assertIn("moe_helpers.hip", cm)
        self.assertIn("r3dh_moe_gemv.hip", cm)
        helpers = (BC / "moe_helpers.hip").read_text(encoding="utf-8")
        self.assertIn('#include "r3dh_moe_gemm_q.hip"', helpers)
        for fn in ("r4d_moe_blockmap_cap", "r4d_moe_blockmap_bytes", "r4d_moe_blockmap_emit", "r4d_moe_in_decode_band"):
            self.assertIn(fn, helpers)
        self.assertFalse(list((BC / "native").glob("r4d_moe*")), "no rewrite residue for the MoE unit in this slice")


if __name__ == "__main__":
    unittest.main()
