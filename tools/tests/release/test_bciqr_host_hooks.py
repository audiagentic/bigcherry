"""RCS29 S03: bc-iqr compiles upstream's host hooks itself and does not look them up in libr3.so or libr4d.so."""
import re
import unittest

from bigcherry.core import paths

COMP = paths.REPO_ROOT / "engines" / "radiance" / "components" / "bc-iqr"
HOOKS = ("r4d_rad_layout_iqr", "r4d_rad_relayout_iqr", "r4d_rad_unrelayout_iqr", "r4d_rad_layout_iqr_embed",
         "r4d_rad_relayout_iqr_embed", "r4d_shape_embed_lookup", "r4d_rad_layout_iqr_vocab", "r4d_rad_relayout_iqr_vocab",
         "r4d_rad_unrelayout_iqr_vocab", "r4d_fuse_gemm_nt_q_gated_iqr")


class BcIqrHostHooks(unittest.TestCase):
    def test_hooks_are_not_dlsym_lookups(self):
        text = (COMP / "bc_iqr_plugin.cpp").read_text(encoding="utf-8")
        looked_up = set(re.findall(r'dlsym\([^,]+,\s*"([^"]+)"', text))
        self.assertFalse(looked_up & set(HOOKS), sorted(looked_up & set(HOOKS)))
        for hook in HOOKS:
            self.assertIn(hook + "(", text, hook)

    def test_host_units_are_compiled_in(self):
        cmake = (COMP / "CMakeLists.txt").read_text(encoding="utf-8")
        for unit in ("r4d_iqr_layout.cpp", "r4d_shapes.cpp", "r4d_fuse.cpp"):
            self.assertIn("libr4d/" + unit, cmake)

    def test_export_boundary_is_pinned(self):
        self.assertIn("local:", (COMP / "exports.map").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
