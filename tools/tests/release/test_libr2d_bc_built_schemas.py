"""The built libr2d-bc declares a schema for the op of every row it lists.

The helper's loader refuses a row whose op no loaded plugin declares a schema for ("implements op ..., which no loaded plugin declares a schema for"), and
gfx1030 lists only libr2d-bc then libr2d (archs.yaml; libr4d is not listed there and the card's own library goes last). Row 0, the shared registry's
quantiser, has op had_quant_act_fp8; libr2d does not declare it, so libr2d-bc must. Card-free: the plugin is listed through the C ABI.

Needs BC_LIBR2D_BC_SO (the built libr2d-bc.so); the component test sets it with BC_REQUIRE_BUILT=1, which makes a missing plugin an error, not a skip."""
import ctypes
import os
import unittest
from pathlib import Path


class Row(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("op", ctypes.c_char_p)]


class Schema(ctypes.Structure):
    _fields_ = [("op", ctypes.c_char_p)]


def load():
    path = os.environ.get("BC_LIBR2D_BC_SO")
    if not path or not Path(path).is_file():
        if os.environ.get("BC_REQUIRE_BUILT") == "1":
            raise AssertionError(f"BC_REQUIRE_BUILT is set but BC_LIBR2D_BC_SO names no built plugin: {path!r}")
        raise unittest.SkipTest("set BC_LIBR2D_BC_SO to the built libr2d-bc.so")
    lib = ctypes.CDLL(path)
    lib.rad_kernel_at.restype = ctypes.POINTER(Row)
    lib.rad_kernel_schema_at.restype = ctypes.POINTER(Schema)
    return lib


class BuiltSchemas(unittest.TestCase):
    def test_every_row_op_has_a_declared_schema(self):
        lib = load()
        rows = {lib.rad_kernel_at(i)[0].op.decode(): lib.rad_kernel_at(i)[0].name.decode() for i in range(lib.rad_kernel_count())}
        declared = {lib.rad_kernel_schema_at(i)[0].op.decode() for i in range(lib.rad_kernel_schema_count())}
        self.assertEqual(sorted(set(rows) - declared), [], "rows whose op the plugin declares no schema for")
        self.assertIn("had_quant_act_fp8", rows)
        self.assertEqual(declared, set(rows))


if __name__ == "__main__":
    unittest.main()
