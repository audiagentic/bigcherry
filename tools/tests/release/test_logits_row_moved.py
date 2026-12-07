"""RCS29 S08: the int8 logits head is served by a libr3d-bc row over upstream's unit; libr3 carries no native rewrite of it."""
import unittest

from bigcherry.core import paths

COMPS = paths.REPO_ROOT / "engines" / "radiance" / "components"


class LogitsRowMoved(unittest.TestCase):
    def test_row_and_unit(self):
        reg = (COMPS / "libr3d-bc" / "registry.cpp").read_text(encoding="utf-8")
        self.assertIn('"logits_gemm_i8_bc"', reg)
        self.assertIn("r3d_rad_logits_gemm_i8", reg)
        unit = (COMPS / "libr3d-bc" / "logits_i8.hip").read_text(encoding="utf-8")
        self.assertIn("#include <r3d_logits_gemm_i8.hip>", unit)

    def test_libr3_rewrite_removed(self):
        self.assertFalse((COMPS / "libr3" / "native" / "r4d_logits_gemm_i8.hip.rw").exists())


if __name__ == "__main__":
    unittest.main()
