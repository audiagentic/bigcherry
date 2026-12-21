"""RUM32 D2-3: the helper rows libr2d-bc serves for gfx1030 (extra_rows.cpp: routed-expert GEMM, gather, gated quantiser) are libr4d's descriptors in every field: name (with _bc), operation, family,
text, constraints, hooks and operand shape. Pinned against fixtures/libr4d_libr2d_moe_rows.json (refresh after a pin bump with
`PYTHONPATH=tools python tools/tests/release/test_libr2d_bc_moe_rows.py --refresh <radiance source tree>`); the owned many-row W4 row rides on the w4a8 row; and, in a built
plugin, the answers (concurrent, chain) and that the W4 integer-activation forms libr2 omitted are not registered."""
import ctypes
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from bigcherry.core import paths

try:
    from . import libr4d_rows as lr
except ImportError:  # run as a script (--refresh)
    sys.path.insert(0, str(Path(__file__).parent))
    import libr4d_rows as lr

BC = paths.REPO_ROOT / "engines" / "radiance" / "components" / "libr2d-bc"
FIXTURE = Path(__file__).parent / "fixtures" / "libr4d_libr2d_moe_rows.json"
ROWS = ["moe_gemm_w4a8", "moe_gemm_i8a8", "moe_gather_bf16", "gated_had_quant_fp8"]
CHAINED = ["moe_gemm_w4a8", "moe_gemm_i8a8", "moe_gather_bf16"]   # the gated quantiser is not in libr4d's kChained
ROW_MAP = {f"{n}_bc": n for n in ROWS}
HAVE_SRC = lr.R4D.is_file()
SO = os.environ.get("BC_LIBR2D_BC_SO")


def extract():
    src = lr.R4D.read_text(encoding="utf-8")
    return {"rows": lr.pp_extract_r4d(lr.SRC, ROWS), **lr.lists(src, ROWS)}


class MoeRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.path = BC / "extra_rows.cpp"

    def test_row_table_matches_libr4d_descriptors_in_every_field(self):
        lr.pp_compare(self, lr.owned_rows(self.path), self.fx["rows"], ROW_MAP)

    def test_row_mutations_are_caught(self):
        text = self.path.read_text(encoding="utf-8")
        for what, (old, new) in {"operation name": ('"moe_gemm_q", "moe"', '"moe_gemm_x", "moe"'), "constraint value": ('RAD_CEQ("group", 128)', 'RAD_CEQ("group", 64)'),
                                 "constraint dtype": ('"i8a8 i8a8h"', '"i8a8"'), "scratch callback": ("r4d_rad_moe_gemm_q_scratch", "nullptr"),
                                 "layout callback": ("r4d_rad_layout_moe_i8,", "r4d_rad_layout_moe_w4,"), "operand shape": ("r4d_shape_moe_gemm_i8,", "nullptr,")}.items():
            self.assertIn(old, text, what)
            with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
                p = Path(td) / "m.cpp"
                p.write_text(text.replace(old, new, 1), encoding="utf-8")
                with self.assertRaises(AssertionError, msg=what):
                    lr.pp_compare(self, lr.owned_rows(p), self.fx["rows"], ROW_MAP)

    def test_flags_follow_libr4d(self):
        for n in ROWS:
            self.assertFalse(any(n.startswith(p) for p in self.fx["stateful_prefixes"]), n)
        self.assertEqual(sorted(self.fx["chained"]), sorted(CHAINED))
        text = self.path.read_text(encoding="utf-8")
        self.assertIn("i < kOwnCount - 1 ? 2 : 0", text)   # every row but the last (the quantiser) is in libr4d's kChained

    def test_no_w4_integer_activation_rows(self):
        text = self.path.read_text(encoding="utf-8")
        self.assertNotIn("w4a8i8", text)

    @unittest.skipUnless(HAVE_SRC, "libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")
    def test_fixture_matches_pinned_source(self):
        want, have = self.fx, extract()
        if want != have:
            self.fail(lr.drift_failure(want, have, "PYTHONPATH=tools python tools/tests/release/test_libr2d_bc_moe_rows.py --refresh <radiance source tree>"))


class BuiltPlugin(unittest.TestCase):
    def test_rows_and_answers(self):
        if not (SO and Path(SO).is_file()):
            self.assertFalse(os.environ.get("BC_REQUIRE_BUILT") == "1", "BC_REQUIRE_BUILT is set but BC_LIBR2D_BC_SO names no built plugin")
            self.skipTest("set BC_LIBR2D_BC_SO to a built libr2d-bc.so")
        lib = ctypes.CDLL(SO)

        class Row(ctypes.Structure):
            _fields_ = [("name", ctypes.c_char_p)]

        lib.rad_kernel_at.restype = ctypes.POINTER(Row)
        index = {lib.rad_kernel_at(i)[0].name.decode(): i for i in range(lib.rad_kernel_count())}
        self.assertEqual(len(index), lib.rad_kernel_count(), "row names are unique")
        want = {"had_quant_act_fp8_bc": (0, 0), "moe_gemm_w4a8_bc": (1, 2), "moe_gemm_i8a8_bc": (1, 2), "moe_gather_bf16_bc": (1, 2),
                "gated_had_quant_fp8_bc": (1, 0), "moe_gemm_w4a8_rows_bc": (0, 0)}
        if "moe_gemm_mxfp4a8_nck_bc" in index:
            for row in ("quant_act_fp8_g32", "relu2_clamped_quant_fp8_g32", "moe_gemm_mxfp4a8", "moe_mxfp4_relu2_fp8"):
                want[row + "_nck_bc"] = (0, 0)
        self.assertEqual(set(index), set(want))
        for name, (concurrent, chain) in want.items():
            i = index[name]
            self.assertEqual((lib.rad_kernel_concurrent(i), lib.rad_kernel_chain(i), lib.rad_kernel_collective(i)), (concurrent, chain, 0), name)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--refresh":
        lr.R4D = Path(sys.argv[2]) / "libr4d" / "r4d_rows.cpp"
        lr.SRC = Path(sys.argv[2])
        FIXTURE.write_text(json.dumps(extract(), indent=1) + "\n", encoding="utf-8")
    else:
        unittest.main()
