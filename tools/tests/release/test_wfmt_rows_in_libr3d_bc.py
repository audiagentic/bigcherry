"""RCS29 S13: the Hadamard E4M3 quantiser row the gfx1100 MoE helper selects (the MXFP4 GEMM rows and the two other quantiser rows left with the 27B q4bc / q6 / q6bc configurations, RUM42).

Pinned here: the owned table against libr4d's descriptors (fixtures/libr4d_wfmt_rows.json; refresh after a pin bump with
`PYTHONPATH=tools python tools/tests/release/test_wfmt_rows_in_libr3d_bc.py --refresh <radiance source tree>`); and, in a built plugin, the row's flags.
"""
import copy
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

RAD = paths.REPO_ROOT / "engines" / "radiance"
BC = RAD / "components" / "libr3d-bc"
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_wfmt_rows.json"
ROWS = ["had_quant_act_fp8"]
ROW_MAP = {f"{n}_bc": n for n in ROWS}
CHAINED = []
HAVE_SRC = lr.R4D.is_file()
SO = os.environ.get("BC_LIBR3D_BC_SO")
REF = os.environ.get("BC_REFERENCE_SO")


def extract():
    src = lr.R4D.read_text(encoding="utf-8")
    return {"rows": lr.pp_extract_r4d(lr.SRC, ROWS), **lr.lists(src, ROWS)}


class WfmtRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.path = BC / "wfmt_rows.cpp"

    def want(self):
        return copy.deepcopy(self.fx["rows"])

    def test_row_table_matches_libr4d_descriptors_in_every_field(self):
        want = self.want()
        want["had_quant_act_fp8"]["launch"] = "bc_r3_had_quant_act_fp8"   # the own launcher of had_quant_act_fp8.hip
        lr.pp_compare(self, lr.owned_rows(self.path), want, ROW_MAP)

    def test_row_mutations_are_caught(self):
        text = self.path.read_text(encoding="utf-8")
        for what, (old, new) in {"constraint value": ('RAD_CEQ("group", R4D_I8_GROUP)', 'RAD_CEQ("group", 64)'),
                                 "dtype": ('RAD_CIN("dtype", "bf16")', 'RAD_CIN("dtype", "w4a8")'), "operand shape": ("r4d_shape_quant_act_fp8", "nullptr")}.items():
            self.assertIn(old, text, what)
            with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
                p = Path(td) / "m.cpp"
                p.write_text(text.replace(old, new, 1), encoding="utf-8")
                with self.assertRaises(AssertionError, msg=what):
                    lr.pp_compare(self, lr.owned_rows(p), self.want(), ROW_MAP)

    def test_flags_follow_libr4d(self):
        for n in ROWS:
            self.assertFalse(any(n.startswith(p) for p in self.fx["stateful_prefixes"]), n)
        self.assertEqual(self.fx["chained"], CHAINED)
        self.assertIn("int bc_wfmt_chain(const RadKernelInfo*) { return 0; }", self.path.read_text(encoding="utf-8"))

    @unittest.skipUnless(HAVE_SRC, "libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")
    def test_fixture_matches_pinned_source(self):
        want, have = self.fx, extract()
        if want != have:
            self.fail(lr.drift_failure(want, have, "PYTHONPATH=tools python tools/tests/release/test_wfmt_rows_in_libr3d_bc.py --refresh <radiance source tree>"))


class BuiltPlugin(unittest.TestCase):
    def test_rows_flags(self):
        if not (SO and Path(SO).is_file()):
            self.assertFalse(os.environ.get("BC_REQUIRE_BUILT") == "1", "BC_REQUIRE_BUILT is set but BC_LIBR3D_BC_SO names no built plugin")
            self.skipTest("set BC_LIBR3D_BC_SO to a built libr3d-bc.so")
        lib = ctypes.CDLL(SO)

        class Row(ctypes.Structure):
            _fields_ = [("name", ctypes.c_char_p)]

        lib.rad_kernel_at.restype = ctypes.POINTER(Row)
        index = {lib.rad_kernel_at(i)[0].name.decode(): i for i in range(lib.rad_kernel_count())}
        self.assertEqual(len(index), lib.rad_kernel_count(), "row names are unique")
        for n in ROWS:
            i = index[f"{n}_bc"]
            self.assertEqual((lib.rad_kernel_concurrent(i), lib.rad_kernel_chain(i), lib.rad_kernel_collective(i)), (1, 2 if n in CHAINED else 0, 0), n)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--refresh"]:
        lr.R4D = Path(sys.argv[2]) / "libr4d" / lr.R4D.name
        lr.SRC = Path(sys.argv[2])
        FIXTURE.write_text(json.dumps(extract(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    else:
        unittest.main()
