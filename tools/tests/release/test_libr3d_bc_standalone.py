"""RCS29 S04: libr3d-bc builds without the libr3 component: no include path, header or text names it."""
import unittest

from bigcherry.core import paths

COMP = paths.REPO_ROOT / "engines" / "radiance" / "components" / "libr3d-bc"
SHIM = paths.REPO_ROOT / "engines" / "radiance" / "shim"


class Libr3dBcStandalone(unittest.TestCase):
    def test_no_libr3_include_or_header(self):
        for name in ("CMakeLists.txt", "residual/units.cmake", "residual/hc_rows.cpp", "registry.cpp"):
            text = (COMP / name).read_text(encoding="utf-8")
            self.assertNotIn("../libr3/", text, name)
            self.assertNotIn("../libr3\"", text, name)
            self.assertNotIn("r3_compat.h\"", text, name)
        self.assertTrue((SHIM / "bc_gfx11_compat.h").is_file())

    def test_e4m3_rules_only_redirect_pack_calls(self):
        header = COMP.parent / "kernel-shared/gfx1100/e4m3.h"
        self.assertNotIn("__builtin_amdgcn_", header.read_text(encoding="utf-8"))
        for unit, calls in (
            ("r4d_q8.h", 2),
            ("r4d_model_bf16.hip", 8),
            ("r4d_quant_act_fp8.hip", 9),
            ("r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip", 2),
        ):
            rules = (COMP / "native" / (unit + ".rw")).read_text(encoding="utf-8")
            total = 0
            for block in rules.split("@@ find ")[1:]:
                count, body = block.split("\n", 1)
                old, new = body.split("@@ end")[0].split("@@ replace\n")
                if old.startswith("#include "):
                    self.assertEqual(new, old + '#include "gfx1100/e4m3.h"\n')
                else:
                    self.assertIn("__builtin_amdgcn_cvt_pk_fp8_f32(", old)
                    self.assertEqual(new, old.replace("__builtin_amdgcn_", "bcg_"))
                    total += int(count)
            self.assertEqual(total, calls, unit)

    def test_shim_stays_small_and_owned(self):
        lines = (SHIM / "bc_gfx11_compat.h").read_text(encoding="utf-8").splitlines()
        self.assertLess(len(lines), 300)
        self.assertFalse([l for l in lines if "r3_" in l or "R3_" in l])


if __name__ == "__main__":
    unittest.main()
