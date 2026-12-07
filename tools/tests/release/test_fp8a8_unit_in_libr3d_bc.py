"""RCS29 S06: the libr4d E4M3 GEMM unit is built by libr3d-bc (no rewrite block: libr4d's text through the shim) with its 2 rows."""
import unittest

from bigcherry.core import paths

BC = paths.REPO_ROOT / "engines" / "radiance" / "components" / "libr3d-bc"
SHIM = paths.REPO_ROOT / "engines" / "radiance" / "shim"


class Fp8a8Unit(unittest.TestCase):
    def test_rows_registered_with_libr4d_answers(self):
        rows = (BC / "fp8a8_rows.cpp").read_text(encoding="utf-8")
        for name in ("gemm_fp8a8_nt_m16_bc", "gemm_fp8a8_tiled_bc"):
            self.assertIn(f'"{name}"', rows)
        self.assertIn("R4D_PRIO_GEMM_FP8_M16", rows)
        self.assertIn("R4D_PRIO_GEMM_FP8_TILED", rows)
        self.assertIn("k == &kRows[0] ? 2 : 0", rows)  # only the narrow row emits chained forms
        reg = (BC / "registry.cpp").read_text(encoding="utf-8")
        self.assertIn("bc_fp8a8_concurrent(k)", reg)
        self.assertIn("bc_fp8a8_chain(k)", reg)

    def test_cmake_builds_unit_through_shim(self):
        cm = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("r4d_gemm_fp8a8.hip", cm)
        self.assertIn("bc_gfx11_fp8.h", cm)
        self.assertIn("fp8a8_rows.cpp", cm)
        self.assertTrue((SHIM / "bc_gfx11_fp8.h").is_file())

    def test_shim_names_are_bcg(self):
        text = (SHIM / "bc_gfx11_fp8.h").read_text(encoding="utf-8")
        self.assertNotIn("r3_", text)
        self.assertIn("__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12", text)


if __name__ == "__main__":
    unittest.main()
