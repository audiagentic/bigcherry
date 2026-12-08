"""Card-free gfx1100 had_quant_act_fp8 row contract; GPU parity is separate."""
import ctypes
import os
import tomllib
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
    def test_row_is_libr4ds_entry_and_there_is_no_own_launcher(self):
        # The own launcher over libr3d's kernel divided the scales by sqrt(128), which the stored weight already carries
        # (docs/evidence/2026-12-08-rcs29-had-quant-fp8-scale): the row is libr4d's entry, as in libr3.
        self.assertFalse((COMP / "had_quant_act_fp8.hip").exists())
        for name in ("registry.cpp", "CMakeLists.txt", "component.toml"):
            self.assertNotIn("r3d_had_quant", (COMP / name).read_text(), name)
        rows = (COMP / "wfmt_rows.cpp").read_text()
        self.assertIn('"had_quant_act_fp8_bc", "had_quant_act_fp8", "quant"', rows)
        self.assertIn("r4d_rad_had_quant_act_fp8, nullptr, nullptr, nullptr, r4d_shape_quant_act_fp8", rows)

    def test_row_counts(self):
        registry = (COMP / "registry.cpp").read_text()
        self.assertIn("rad_kernel_count(void) { return kOwnRows + bc_i8a8_row_count() + bc_fp8a8_row_count() + bc_moe_iqr_row_count() + bc_moe_w4i8_row_count() + bc_attn_prefill_row_count() + bc_attn_gqa8_row_count() + bc_attn_decode_row_count() + bc_attn_gqa12_row_count() + bc_quant_vit_row_count() + bc_kv_store_row_count() + bc_moe_bf16_row_count() + bc_fused_quant_row_count() + bc_dense_gdn_row_count() + bc_hc_row_count() + bc_collectives_row_count() + bc_moe_helper_row_count() + bc_wfmt_row_count(); }", registry)
        self.assertIn("i == 0 ? &kRow : i == 1 ? &kHcReadRow : i == 2 ? &kLogitsI8Row : moved_row_at(i - kOwnRows)", registry)


if __name__ == "__main__":
    unittest.main()
