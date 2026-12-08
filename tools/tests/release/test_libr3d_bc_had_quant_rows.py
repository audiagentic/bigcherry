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
    def test_includes_pristine_native_kernel_and_shape_source(self):
        spec = tomllib.loads((COMP / "component.toml").read_text())
        inputs = spec["coupling"]["upstream-files"]
        globs = spec["coupling"]["upstream-source-globs"]
        for file in ("libr3d/r3d_had_quant.hip", "libr3d/r3d_shapes.cpp"):
            self.assertIn(file, inputs)
            self.assertIn(file, globs)
            self.assertFalse((COMP / Path(file).name).exists(),
                             "the upstream source must not be copied into this component")
        self.assertIn("#include <r3d_had_quant.hip>",
                      (COMP / "had_quant_act_fp8.hip").read_text())
        self.assertIn("#include <r3d_shapes.cpp>", (COMP / "shapes.cpp").read_text())
        cmake = (COMP / "CMakeLists.txt").read_text()
        self.assertIn('"\u0024{CMAKE_CURRENT_SOURCE_DIR}/had_quant_act_fp8.hip"', cmake)
        self.assertIn('"\u0024{CMAKE_CURRENT_SOURCE_DIR}/shapes.cpp"', cmake)
        self.assertIn("HIP_VISIBILITY_PRESET hidden", cmake)

    def test_multigroup_launch_uses_upstream_single_group_geometry(self):
        code = (COMP / "had_quant_act_fp8.hip").read_text()
        for expected in ('r3d_geti_or(a, "group", group) != group',
                         "n % group", "groups_per_row = n / group",
                         "M * groups_per_row", "had_quant_single_kernel<HadOutFmt::Fp8, HadGateMode::None, 0>",
                         "(uint32_t)group", "r3d_numel(sc) < M * groups_per_row"):
            self.assertIn(expected, code)
        self.assertNotIn("__global__", code)
        self.assertNotIn("r3d_fwht_wave<", code)
        self.assertNotIn("for (long long group", code)

    def test_second_row_matches_retained_quantiser_contract(self):
        registry = (COMP / "registry.cpp").read_text()
        patch = (ROOT / "engines/radiance/patches/rad0046_retained_moe_rows/patch.py").read_text()
        self.assertIn('"had_quant_act_fp8_bc", "had_quant_act_fp8", "quant"', registry)
        for phrase in ("128-wide Hadamard followed by symmetric E4M3 quantisation",
                       "n a multiple of 128, group 128",
                       "bf16 input, row-major E4M3 codes and f32 scales"):
            self.assertIn(phrase, registry)
            self.assertIn(phrase, patch)
        for constraint in ('RAD_CDIV("n", R3D_FP8_BLOCK)',
                           'RAD_CEQ("group", R3D_FP8_BLOCK)',
                           'RAD_CIN("dtype", "bf16")'):
            self.assertIn(constraint, registry)
        self.assertIn("R3D_PRIO_ONLY", registry)
        self.assertIn("r3d_shape_had_quant_act_fp8", registry)
        self.assertIn("rad_kernel_count(void) { return kOwnRows + bc_i8a8_row_count() + bc_fp8a8_row_count() + bc_moe_iqr_row_count() + bc_moe_w4i8_row_count() + bc_attn_prefill_row_count() + bc_attn_gqa8_row_count() + bc_attn_decode_row_count() + bc_attn_gqa12_row_count() + bc_quant_vit_row_count() + bc_kv_store_row_count() + bc_moe_bf16_row_count() + bc_fused_quant_row_count() + bc_dense_gdn_row_count() + bc_hc_row_count() + bc_collectives_row_count() + bc_moe_helper_row_count() + bc_wfmt_row_count(); }", registry)
        self.assertIn("i == 0 ? &kRow : i == 1 ? &kHadRow : i == 2 ? &kHcReadRow : i == 3 ? &kLogitsI8Row : moved_row_at(i - kOwnRows)", registry)


@unittest.skipUnless(SO.is_file(), "build libr3d-bc to inspect its row table")
class BuiltLibraryTests(unittest.TestCase):
    def test_had_quant_row_and_wide_iq8r_coexist(self):
        lib = ctypes.CDLL(str(SO), mode=ctypes.RTLD_LOCAL)
        lib.rad_kernel_count.restype = ctypes.c_int
        lib.rad_kernel_schema_count.restype = ctypes.c_int
        lib.rad_kernel_at.restype = ctypes.POINTER(Row)
        lib.rad_kernel_at.argtypes = [ctypes.c_int]
        self.assertEqual(lib.rad_kernel_count(), 3)
        self.assertEqual(lib.rad_kernel_schema_count(), 0)
        self.assertFalse(lib.rad_kernel_at(-1))
        self.assertFalse(lib.rad_kernel_at(3))
        iq8r = lib.rad_kernel_at(0).contents
        self.assertEqual(iq8r.name, b"gemm_nt_q_iq8r_halo_tiled_bc")
        had = lib.rad_kernel_at(1).contents
        self.assertEqual((had.name, had.op, had.family),
                         (b"had_quant_act_fp8_bc", b"had_quant_act_fp8", b"quant"))
        self.assertEqual(had.domain, 0)  # RAD_DOMAIN_DEVICE
        self.assertEqual(had.priority, 50)  # upstream R3D_PRIO_ONLY
        self.assertEqual(had.n_constraints, 3)
        self.assertEqual([(c.key, c.op, c.ival, c.sval) for c in
                          (had.constraints[i] for i in range(had.n_constraints))], [
            (b"n", 3, 128, None),      # RAD_C_DIV
            (b"group", 0, 128, None),  # RAD_C_EQ
            (b"dtype", 4, 0, b"bf16"), # RAD_C_IN
        ])
        self.assertTrue(had.launch)
        self.assertTrue(had.opd_shape)
        self.assertFalse(had.scratch)
        self.assertFalse(had.layout)
        self.assertFalse(had.relayout)


if __name__ == "__main__":
    unittest.main()
