"""RCS29 S03: libr4d-bc compiles upstream's host hooks itself and does not look them up in libr3.so or libr4d.so."""
import re
import unittest

from bigcherry.core import paths

COMP = paths.REPO_ROOT / "engines" / "radiance" / "components" / "libr4d-bc"
SHARED = COMP.parent / "kernel-shared" / "iqr"
HOOKS = ("r4d_rad_layout_iqr", "r4d_rad_relayout_iqr", "r4d_rad_unrelayout_iqr")


class Libr4dBcIqrHostHooks(unittest.TestCase):
    def test_hooks_are_not_dlsym_lookups(self):
        text = (SHARED / "iqr_rows.cpp").read_text(encoding="utf-8")
        looked_up = set(re.findall(r'dlsym\([^,]+,\s*"([^"]+)"', text))
        self.assertFalse(looked_up & set(HOOKS), sorted(looked_up & set(HOOKS)))
        self.assertNotIn("r4d_fuse_gemm_nt_q_gated_iqr", text)
        for hook in HOOKS:
            self.assertRegex(text, r"\b" + hook + r"\b", hook)

    def test_nothing_is_read_from_another_library(self):
        """RCS29 S03b: the 8-bit GEMM helpers are compiled in; no dlsym, no libr3 include or name in the build."""
        text = (SHARED / "iqr_rows.cpp").read_text(encoding="utf-8")
        self.assertNotIn("dlsym", text)
        self.assertNotIn("dlopen", text)
        cmake = (COMP / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertNotIn("../libr3", cmake)
        self.assertIn("bc_add_iqr_rows(libr4d-bc)", cmake)
        self.assertIn("bc_8a8_host.cpp", (SHARED / "iqr.cmake").read_text(encoding="utf-8"))
        self.assertIn("/r4d_keyed.hip", cmake)
        for name in ("bc_iqr_gemm.hip", "bc_gemm_8a8_prefill.h"):
            self.assertNotIn("r3_compat.h\"", (SHARED / name).read_text(encoding="utf-8"), name)

    def test_gemm_launch_defaults_are_libr3d_bcs(self):
        """The W4 unit's r4d_cfg_gemm is defined here (r4d_cfg_gemm.cpp, not read from another plugin's source); its defaults are those of libr3d-bc's, which is pinned to libr4d."""
        mine = (COMP / "r4d_cfg_gemm.cpp").read_text(encoding="utf-8")
        theirs = (COMP.parent / "libr3d-bc" / "r4d_cfg.cpp").read_text(encoding="utf-8")
        keys = re.findall(r'out->(\w+) = key\("(\w+)", (-?\d+)\);', mine)
        self.assertEqual(len(keys), 5)
        for field, key, default in keys:
            self.assertIn(f'out->{field} = key("{key}", {default});', theirs, key)
        self.assertIn("r4d_cfg_gemm.cpp", (COMP / "CMakeLists.txt").read_text(encoding="utf-8"))

    def test_host_units_are_compiled_in(self):
        cmake = (COMP / "CMakeLists.txt").read_text(encoding="utf-8")
        for unit in ("r4d_iqr_layout.cpp", "r4d_fuse.cpp"):
            self.assertIn("/" + unit, cmake)
        self.assertIn("${r4d}/r4d_shapes.cpp", cmake)

    def test_export_boundary_is_pinned(self):
        self.assertIn("LINKER:--no-undefined", (COMP / "CMakeLists.txt").read_text(encoding="utf-8"))
        self.assertIn("local:", (COMP / "exports.map").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
