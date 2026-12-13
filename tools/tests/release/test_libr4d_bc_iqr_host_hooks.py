"""RCS29 S03: libr4d-bc compiles upstream's host hooks itself and does not look them up in libr3.so or libr4d.so."""
import re
import unittest

from bigcherry.core import paths

COMP = paths.REPO_ROOT / "engines" / "radiance" / "components" / "libr4d-bc"
HOOKS = ("r4d_rad_layout_iqr", "r4d_rad_relayout_iqr", "r4d_rad_unrelayout_iqr", "r4d_rad_layout_iqr_embed",
         "r4d_rad_relayout_iqr_embed", "r4d_shape_embed_lookup", "r4d_rad_layout_iqr_vocab", "r4d_rad_relayout_iqr_vocab",
         "r4d_rad_unrelayout_iqr_vocab", "r4d_fuse_gemm_nt_q_gated_iqr")


class Libr4dBcIqrHostHooks(unittest.TestCase):
    def test_hooks_are_not_dlsym_lookups(self):
        text = (COMP / "extra_rows.cpp").read_text(encoding="utf-8")
        looked_up = set(re.findall(r'dlsym\([^,]+,\s*"([^"]+)"', text))
        self.assertFalse(looked_up & set(HOOKS), sorted(looked_up & set(HOOKS)))
        for hook in HOOKS:
            self.assertRegex(text, r"\b" + hook + r"\b", hook)

    def test_nothing_is_read_from_another_library(self):
        """RCS29 S03b: the 8-bit GEMM helpers are compiled in; no dlsym, no libr3 include or name in the build."""
        text = (COMP / "extra_rows.cpp").read_text(encoding="utf-8")
        self.assertNotIn("dlsym", text)
        self.assertNotIn("dlopen", text)
        cmake = (COMP / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertNotIn("../libr3", cmake)
        self.assertIn("bc_8a8_host.cpp", cmake)
        self.assertIn("/r4d_keyed.hip", cmake)
        for name in ("bc_iqr_gemm.hip", "bc_iqr_vocab.hip", "bc_gemm_8a8_prefill.h"):
            self.assertNotIn("r3_compat.h\"", (COMP / name).read_text(encoding="utf-8"), name)

    def test_host_units_are_compiled_in(self):
        cmake = (COMP / "CMakeLists.txt").read_text(encoding="utf-8")
        for unit in ("r4d_iqr_layout.cpp", "r4d_fuse.cpp"):
            self.assertIn("/" + unit, cmake)
        self.assertIn("#include <r4d_shapes.cpp>", (COMP / "shapes.cpp").read_text(encoding="utf-8"))   # compiled in through shapes.cpp

    def test_export_boundary_is_pinned(self):
        self.assertIn("local:", (COMP / "exports.map").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
