"""RCS29 S08, RUM45: the int8 logits head is served by a libr3d-bc row over libr4d's own unit and hooks, compiled through the shim headers with no rewrite."""
import unittest

from bigcherry.core import paths

COMPS = paths.REPO_ROOT / "engines" / "radiance" / "components"


class LogitsRowMoved(unittest.TestCase):
    def test_row_and_unit(self):
        reg = (COMPS / "libr3d-bc" / "registry.cpp").read_text(encoding="utf-8")
        self.assertIn('"logits_gemm_i8_bc"', reg)
        self.assertIn("r4d_rad_logits_gemm_i8", reg)
        self.assertIn("r4d_rad_layout_i8_logits", reg)
        self.assertNotIn("r3d_rad_logits_gemm_i8", reg)
        self.assertFalse((COMPS / "libr3d-bc" / "logits_i8.hip").exists())
        cmake = (COMPS / "libr3d-bc" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn('#include \\"../r4d-src/r4d_logits_gemm_i8.hip\\"', cmake)
        self.assertNotIn("r3d_logits_gemm_i8", cmake)


if __name__ == "__main__":
    unittest.main()
