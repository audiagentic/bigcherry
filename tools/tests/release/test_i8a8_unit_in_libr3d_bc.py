"""RCS29 S06: the libr4d int8 GEMM unit is built by libr3d-bc, with its native block rules and the 8 rows.

Transitional: libr3 keeps its own copy of the same blocks (it still serves the shipped configs); the two copies must stay the same
up to the shim rename, so neither can drift before libr3 goes at the cutover. The 8a8 prefill header rule is shared with
gemm_fp8a8 and moe_iqr, which stay in libr3 for now: the copy in libr3d-bc is deleted in the PR that moves the last of them.
"""
import re
import unittest

from bigcherry.core import paths

COMPS = paths.REPO_ROOT / "engines" / "radiance" / "components"
BC, R3 = COMPS / "libr3d-bc", COMPS / "libr3"
RULES = ("r4d_gemm_i8a8.hip.rw", "r4d_gemm_8a8_prefill.h.rw")
ROWS = ("gemm_i8a8_nt_m16_bc", "gemm_i8a8_multi_m16_bc", "gemm_i8a8_tiled_bc", "gemm_i8a8_row_bc", "gemm_iq8r_nt_m16_bc",
        "gemm_iq8r_tiled_bc", "gemm_i8a8_rb8_tiled_bc", "gemm_i8a8_rb32_tiled_bc")


def blocks(path):
    """(find, replace) text of every block, comments between blocks dropped."""
    out, find, repl, cur = [], None, None, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("@@ find"):
            cur = find = []
        elif line.startswith("@@ replace"):
            cur = repl = []
        elif line.startswith("@@ end"):
            out.append(("\n".join(find), "\n".join(repl)))
            cur = None
        elif cur is not None:
            cur.append(line)
    return out


def renamed(text):
    """libr3's shim names and constants as libr3d-bc spells them."""
    text = re.sub(r"\br3_(i2|i4|i8|bytes_12_to_11|acc_i32_11_to_12)\b", r"bcg_\1", text)
    return re.sub(r"\bk(DropAhead|LiveRegs|RingRegs|VgprFilePerSimd)\b", r"k\1_gfx11_bc", text)


class I8A8InBc(unittest.TestCase):
    def test_rule_blocks_match_libr3_up_to_the_rename(self):
        for name in RULES:
            mine, theirs = blocks(BC / "native" / name), blocks(R3 / "native" / name)
            self.assertTrue(mine, name)
            self.assertEqual(mine, [(f, renamed(r)) for f, r in theirs], name)

    def test_no_libr3_names_in_the_owned_rules(self):
        for name in RULES:
            text = "\n".join(r for _, r in blocks(BC / "native" / name))
            self.assertNotRegex(text, r"\br3_|\bR3_", name)

    def test_rows_registered(self):
        rows = (BC / "i8a8_rows.cpp").read_text(encoding="utf-8")
        for row in ROWS:
            self.assertIn(f'"{row}"', rows)
        self.assertEqual(rows.count("    row(\""), len(ROWS))

    def test_build_uses_the_shared_script_and_own_shim(self):
        cmake = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("../../rewrite/r3_rewrite.py", cmake)
        self.assertNotIn("../libr3", cmake)
        self.assertIn("bc_gfx11_i8.h", cmake)
        self.assertIn("visibility push(default)", cmake)   # rad_plugin_freed of r4d_keyed.hip must be exported
        self.assertLess(len((COMPS.parent / "shim" / "bc_gfx11_i8.h").read_text(encoding="utf-8").splitlines()), 300)


if __name__ == "__main__":
    unittest.main()
