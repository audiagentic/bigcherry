"""RCS29 S13: the Hadamard E4M3 quantiser row the gfx1100 MoE helper selects (the MXFP4 GEMM rows and the two other quantiser rows left with the 27B q4bc / q6 / q6bc configurations, RUM42).

The row is owned: upstream's libr4d has no descriptor for it, so its contract is pinned here; and, in a built plugin, its flags.
"""
import ctypes
import os
import sys
import unittest
from pathlib import Path

from bigcherry.core import paths

try:
    from . import libr4d_rows as lr
except ImportError:  # run as a script
    sys.path.insert(0, str(Path(__file__).parent))
    import libr4d_rows as lr

BC = paths.REPO_ROOT / "engines" / "radiance" / "components" / "libr3d-bc"
ROWS = ["had_quant_act_fp8"]
CHAINED = []
SO = os.environ.get("BC_LIBR3D_BC_SO")


class WfmtRows(unittest.TestCase):
    def test_the_owned_row_states_its_contract(self):
        row = lr.owned_rows(BC / "moe/wfmt_rows.cpp")["had_quant_act_fp8_bc"]
        self.assertEqual((row["op"], row["launch"], row["opd_shape"], row["priority"]),
                         ("had_quant_act_fp8", "bc_r3_had_quant_act_fp8", "r4d_shape_quant_act_fp8", "R4D_PRIO_ONLY"))
        self.assertEqual(row["constraints"], [["n", "RAD_C_DIV", "R4D_I8_GROUP", "0"], ["group", "RAD_C_EQ", "R4D_I8_GROUP", "0"],
                                              ["dtype", "RAD_C_IN", "0", "bf16"]])
        self.assertTrue(row["count_matches_array"])
        self.assertIn("int bc_wfmt_chain(const RadKernelInfo*) { return 0; }", (BC / "moe/wfmt_rows.cpp").read_text(encoding="utf-8"))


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
    unittest.main()
