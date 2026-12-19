"""Card-free gfx1100 had_quant_act_fp8 row contract; GPU parity is separate."""
import ctypes
import os
import tomllib
import re
import unittest
from pathlib import Path

from bigcherry.core import paths

ROOT = paths.REPO_ROOT
COMP = ROOT / "engines/radiance/components/libr3d-bc"
BUILD = Path(os.environ.get("RUM32_LIBR3D_BC_BUILD", str(ROOT / ".build-rum32-libr3d-bc")))
SO = Path(os.environ.get("RUM32_LIBR3D_BC_SO",
                         str(BUILD / "radiance_home/kernels/libr3d-bc.so")))


class Constraint(ctypes.Structure):
    _fields_ = [("key", ctypes.c_char_p), ("op", ctypes.c_int),
                ("ival", ctypes.c_longlong), ("sval", ctypes.c_char_p)]


class Row(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p), ("op", ctypes.c_char_p),
        ("family", ctypes.c_char_p), ("computes", ctypes.c_char_p),
        ("shape", ctypes.c_char_p), ("dtypes", ctypes.c_char_p),
        ("domain", ctypes.c_int), ("priority", ctypes.c_int),
        ("constraints", ctypes.POINTER(Constraint)), ("n_constraints", ctypes.c_int),
        ("tunables", ctypes.c_void_p), ("n_tunables", ctypes.c_int),
        ("tune_valid", ctypes.c_void_p), ("init", ctypes.c_void_p),
        ("fini", ctypes.c_void_p), ("launch", ctypes.c_void_p),
        ("scratch", ctypes.c_void_p), ("layout", ctypes.c_void_p),
        ("relayout", ctypes.c_void_p), ("opd_shape", ctypes.c_void_p),
        ("unrelayout", ctypes.c_void_p), ("replaces", ctypes.c_void_p),
        ("capabilities", ctypes.c_uint64),
    ]


class DeclarationTests(unittest.TestCase):
    def test_the_own_launcher_is_the_rotated_quantiser_and_rescales_nothing(self):
        # A launcher that divided the scales by sqrt(128), which the stored weight already carries, was wrong
        # (docs/evidence/2026-12-08-rcs29-had-quant-fp8-scale): the own one only selects the rotated quantiser.
        launcher = (COMP / "had_quant_act_fp8.hip").read_text()
        self.assertIn("#include <r4d_quant_act_fp8.hip>", launcher)
        self.assertIn("return rad_quant_act_fp8(a, s, true);", launcher)
        self.assertNotIn("sqrt", launcher)
        rows = (COMP / "wfmt_rows.cpp").read_text()
        self.assertIn('"had_quant_act_fp8_bc", "had_quant_act_fp8", "quant"', rows)
        self.assertIn("bc_r3_had_quant_act_fp8, nullptr, nullptr, nullptr, r4d_shape_quant_act_fp8", rows)

    def test_row_counts(self):
        registry = (COMP / "registry.cpp").read_text()
        # The count is the own rows plus every row table the registry declares, (not a second literal of the list).
        tables = re.findall(r"^int (bc_\w+_row_count)\(\);", registry, re.M)
        body = re.search(r"rad_kernel_count\(void\) \{ return kOwnRows((?: \+ bc_\w+_row_count\(\))+); \}", registry)
        self.assertIsNotNone(body)
        self.assertEqual(sorted(re.findall(r"bc_\w+_row_count", body.group(1))), sorted(tables))
        self.assertIn("i == 0 ? &kRow : i == 1 ? &kHcReadRow : i == 2 ? &kLogitsI8Row : moved_row_at(i - kOwnRows)", registry)


if __name__ == "__main__":
    unittest.main()
