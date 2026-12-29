"""RUM22: DeepSeek-V4.1's element, sparse-attention and native-block GEMM rows are tested on gfx1100 by libr3d-exp from libr4d's own row text.

ds41_rows.cpp does not copy descriptors: it includes libr4d's r4d_ds41_elem.inc and r4d_ds41_sparse.inc inside its own table, so every field is libr4d's by
construction. Pinned here: that structure, the "_bc" names of the served copy, that the two units are built through the compat header alone, that the rows are registered
(and answer concurrent 1), and that the units stay outside the production gfx11 composition."""
import re
import tomllib
import unittest

from bigcherry.core import paths
from bigcherry.core.component_coupling import component_build_text

ENGINE = paths.REPO_ROOT / "engines" / "radiance"
BC = ENGINE / "components" / "libr3d-exp"
SRC = paths.REPO_ROOT / "vendor" / "radiance" / "libr4d"
UNITS = ("r4d_ds41_elem", "r4d_ds41_sparse", "r4d_ds41_ggml", "r4d_ds41_ggml_mr", "r4d_ggml_wmma")
ROW_FILES = ("r4d_ds41_elem", "r4d_ds41_sparse", "r4d_ds41_ggml")


class Ds41Rows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = (BC / "ds41_rows.cpp").read_text(encoding="utf-8")
        cls.cmake = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        cls.registry = (BC / "registry.cpp").read_text(encoding="utf-8")

    def test_rows_are_libr4d_text_not_a_copy(self):
        for unit in ROW_FILES:
            inc = f'#include "{unit}.inc"'
            self.assertEqual(self.rows.count(inc), 2, inc)  # once for the specs, once inside the table
        self.assertIn("#define R4D_DS41_SPECS", self.rows)
        self.assertIn("#define R4D_DS41_ROWS", self.rows)
        self.assertNotIn("RadConstraint k_", self.rows)  # no hand-written descriptor
        self.assertIn('std::string(r.name) + "_bc"', self.rows)  # the served copy is renamed, the descriptors are not touched

    def test_units_are_built_through_the_compat_header_alone(self):
        for unit in UNITS[:2]:
            self.assertIn(unit, self.cmake)
        for unit in UNITS[2:]:
            self.assertIn(unit, self.cmake)  # the ggml group, with its one prefetch define
        self.assertIn("#define __builtin_amdgcn_s_prefetch_data(p, n) ((void)(p), (void)(n))\\n#include", self.cmake)
        self.assertNotIn(".rw", "".join(l for l in self.cmake.splitlines() if "ds41" in l))
        self.assertIn('#include \\"bc_gfx11_compat.h\\"\\n#include \\"../r4d-src/${u}.hip\\"', self.cmake)
        self.assertIn("${ds41_wrappers}", self.cmake)
        self.assertIn("ds41_rows.cpp", self.cmake)

    def test_ggml_dispatcher_has_all_upstream_launchers(self):
        if not (SRC / "CMakeLists.txt").is_file():
            self.skipTest("no radiance source")
        upstream = (SRC / "CMakeLists.txt").read_text(encoding="utf-8")
        units = set(re.findall(r'"(r4d_ds41_ggml\w*)\|', upstream))
        self.assertIn("r4d_ds41_ggml", units)
        files = tomllib.loads((BC / "component.toml").read_text(encoding="utf-8"))["coupling"]["upstream-files"]
        wrappers = set(re.findall(r"\br4d_ds41_ggml\w*", self.cmake))
        for unit in sorted(units):
            self.assertIn(unit, wrappers)
            self.assertIn(f"libr4d/{unit}.hip", files)

    def test_rows_are_registered_and_concurrent(self):
        self.assertIn("bc_ds41_row_count()", self.registry)
        self.assertIn("bc_ds41_owns(k)", self.registry)
        self.assertIn("return bc_ds41_row_at(", self.registry)

    def test_units_are_experimental_only(self):
        groups = tomllib.loads((ENGINE / "gfx11-not-built.toml").read_text(encoding="utf-8"))["group"]
        listed = {u for group in groups if BC.name in group["reason"] for u in group["units"]}
        self.assertEqual(set(UNITS), listed.intersection(UNITS))
        production = component_build_text(ENGINE / "components/libr3d-bc")
        for unit in UNITS:
            self.assertIn(unit, self.cmake)
            self.assertNotIn(unit, production)

    def test_inc_files_define_the_expected_row_names(self):
        if not (SRC / "r4d_ds41_elem.inc").is_file():
            self.skipTest("no radiance source")
        names = set()
        for unit in ROW_FILES:
            text = (SRC / f"{unit}.inc").read_text(encoding="utf-8")
            rows = text[text.index("#elif defined(R4D_DS41_ROWS)"):]
            names |= set(re.findall(r'^(?:ROW_DEV(?:_NOTUNE)?\()?\{? ?"([a-z0-9_]+)"', rows, re.M))
        for expected in ("gemm_nt_ggml_qk256_gemv", "ds41_attn_sparse_sink_d512_bf16", "ds41_index_topk", "mhc_mix_bf16", "token_map_i32", "router_scored_topk_f32"):
            self.assertIn(expected, names)


if __name__ == "__main__":
    unittest.main()
