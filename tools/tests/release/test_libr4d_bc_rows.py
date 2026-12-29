"""RUM32: card-free one-row override contract, with optional built-SO inspection."""
import ctypes
import os
import tomllib
import unittest

from bigcherry.core import paths

ROOT = paths.REPO_ROOT
COMP = ROOT / "engines/radiance/components/libr4d-bc"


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
    def test_manifest_and_one_upstream_include(self):
        spec = tomllib.loads((COMP / "component.toml").read_text())
        self.assertEqual(spec["name"], "libr4d-bc")
        self.assertEqual(spec["targets"], ["gfx1201"])   # one card per library: a library is masked by card as a whole
        # gfx1100 gets the same IQR rows from libr3d-bc, compiled from these sources.
        fragment = (COMP.parent / "kernel-shared" / "iqr" / "iqr.cmake").read_text()
        for source in ("iqr_rows.cpp", "bc_8a8_host.cpp", "bc_iqr_gemm.hip"):
            self.assertIn("${bc_iqr}/" + source, fragment)
        self.assertEqual(spec["outputs"], ["kernels/libr4d-bc.so"])
        self.assertLessEqual({"libr4d/r4d_quant_act_fp8.hip", "libr4d/r4d_shapes.cpp"}, set(spec["coupling"]["upstream-source-globs"]))
        native = (COMP / "had_quant_act_fp8.hip").read_text()
        self.assertIn("#include <r4d_quant_act_fp8.hip>", native)
        self.assertIn("return rad_quant_act_fp8(a, stream, true);", native)
        self.assertFalse((COMP / "r4d_quant_act_fp8.hip").exists(),
                         "never fork or copy the upstream HIP unit into BigCherry")
        cmake = (COMP / "CMakeLists.txt").read_text()
        self.assertIn("${r4d}/r4d_shapes.cpp", cmake)
        self.assertNotRegex(cmake, r"v\d+\.\d+\.\d+", "a version literal would pin the component to one release")
        self.assertIn("--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map", cmake)   # the export boundary: the plugin ABI and the IQR overlay's names only

    def test_the_row_s_own_op_is_declared_here(self):
        # libr4d declares no schema for had_quant_act_fp8, and the loader refuses a row whose op nothing declares.
        self.assertIn("std::vector<RadKernelInfo> named{kRow};", (COMP.parent / "kernel-shared/host/registry.cpp").read_text())

    def test_exact_single_row_contract(self):
        registry = (COMP.parent / "kernel-shared/host/registry.cpp").read_text()
        self.assertIn('"had_quant_act_fp8_bc", "had_quant_act_fp8", "quant"', registry)
        for phrase in ("128-wide Hadamard followed by symmetric E4M3 quantisation",
                       "n a multiple of 128, group 128",
                       "bf16 input, row-major E4M3 codes and f32 scales"):
            self.assertIn(phrase, registry)
        for entry in ('RAD_CDIV("n", R4D_I8_GROUP)',
                      'RAD_CEQ("group", R4D_I8_GROUP)',
                      'RAD_CIN("dtype", "bf16")'):
            self.assertIn(entry, registry)
        self.assertIn("R4D_PRIO_ONLY", registry)
        self.assertIn("r4d_shape_quant_act_fp8", registry)
        self.assertIn("return 1 + bc_extra_row_count(); }", registry)  # rad_kernel_count: the one row, then a component's extra rows (libr4d-bc's are the IQR rows of extra_rows.cpp)
        self.assertIn("return 0; }", registry)  # no separate schemas


class Libr2dBcDeclarationTests(unittest.TestCase):
    """libr2d-bc is libr4d-bc's row built for gfx1030, plus its own routed-expert rows and owned kernels (RUM32 D2-3): no copy of an upstream unit."""

    def test_all_owned_gemv_rows_share_the_geometry_selector(self):
        components = COMP.parent
        launcher = (components / "kernel-shared/w4/r2_w4_gemv_launch.h").read_text()
        self.assertIn("select_rows_gemv<TOKEN>(g.N, g.N_odd, g.K, g.K_odd)", launcher)
        self.assertIn("hipLaunchKernelGGL(kernel,", launcher)
        self.assertIn("dim3((uint32_t)g.y_rows, ((uint32_t)g.Nmax", launcher)
        self.assertIn("dim3(r3_moe_gpu::kRowsGemvThreads)", launcher)
        self.assertIn("gemv_lds_bytes(g.Kmax)", launcher)
        for plugin in ("libr2d-bc", "libr3d-bc", "libr4d-bc"):
            with self.subTest(plugin=plugin):
                unit = "r2_w4_rows.hip" if plugin == "libr2d-bc" else "w4_gemv_row.hip"
                row = (components / plugin / unit).read_text()
                self.assertIn('#include "../kernel-shared/w4/r2_w4_gemv_launch.h"', row)
                cmake = (components / plugin / "CMakeLists.txt").read_text()
                self.assertEqual(cmake.count("../kernel-shared/w4/r2_w4_rows_contract.cpp"), 1)
                self.assertIn("W4Form::Gemv", row)
                self.assertIn("launch_gemv_form<", row)
                self.assertNotIn("lane_moe_rows_w4_gemv<", row)

    def test_shares_libr4d_bc_sources(self):
        comp = ROOT / "engines/radiance/components/libr2d-bc"
        spec = tomllib.loads((comp / "component.toml").read_text())
        self.assertEqual((spec["name"], spec["targets"], spec["outputs"]),
                         ("libr2d-bc", ["gfx1030"], ["kernels/libr2d-bc.so"]))
        self.assertEqual(sorted(p.name for p in comp.iterdir()), ["CMakeLists.txt", "README.md", "component.toml", "extra_rows.cpp", "r2_i8_tile_test.hip", "r2_w4_rows.h", "r2_w4_rows.hip", "r2_w4_rows_test.cpp"])
        cmake = (comp / "CMakeLists.txt").read_text()
        self.assertIn("../kernel-shared/host/registry.cpp", cmake)
        self.assertIn("${r4d}/r4d_shapes.cpp", cmake)
        self.assertNotIn("${shared}/had_quant_act_fp8.hip", cmake)
        self.assertIn(" ${tile}/had_quant_act_fp8.hip ", cmake)
        self.assertIn("-include;r3_compat.h", cmake)
        self.assertIn('BC_PLUGIN_NAME="libr2d-bc" BC_PLUGIN_ARCH="gfx1030"', cmake)


@unittest.skipUnless(os.environ.get("RUM32_LIBR4D_BC_SO"),
                     "set RUM32_LIBR4D_BC_SO to inspect the built library without a card")
class BuiltLibraryTests(unittest.TestCase):
    def test_only_row_and_expected_constraints(self):
        lib = ctypes.CDLL(os.environ["RUM32_LIBR4D_BC_SO"], mode=ctypes.RTLD_LOCAL)
        lib.rad_kernel_count.restype = ctypes.c_int
        lib.rad_kernel_schema_count.restype = ctypes.c_int
        lib.rad_kernel_at.restype = ctypes.POINTER(Row)
        lib.rad_kernel_at.argtypes = [ctypes.c_int]
        self.assertEqual(lib.rad_kernel_count(), 11)
        self.assertEqual(lib.rad_kernel_schema_count(), 4)
        self.assertFalse(lib.rad_kernel_at(-1))
        self.assertFalse(lib.rad_kernel_at(11))
        self.assertEqual(lib.rad_kernel_at(10).contents.name, b"gemm_iq8r_tiled_bc")
        self.assertEqual((lib.rad_kernel_concurrent(10), lib.rad_kernel_chain(10)), (1, 0))
        self.assertEqual([lib.rad_kernel_at(i).contents.name for i in range(6, 10)], [
            b"attn_prefill_h128_gqa16_b16i8_bc", b"attn_decode_h128_gqa16_b16i8_bc",
            b"attn_window_h128_gqa16_b16i8kv_bc", b"attn_decode_h128_gqa16w_b16i8kv_bc"])
        self.assertEqual([lib.rad_kernel_chain(i) for i in range(6, 10)], [0, 2, 2, 2])
        self.assertEqual([lib.rad_kernel_at(i).contents.name for i in range(1, 6)],
                         [b"bc_gemm_iqr_nt_m64", b"bc_gemm_iqr_tiled", b"moe_gemm_w4a8_gemv_bc", b"gemm_iq8r_nt_m16_bc",
                          b"qkv_norm_rope_kv_store_h128_b16i8_bc"])
        row = lib.rad_kernel_at(0).contents
        self.assertEqual((row.name, row.op, row.family),
                         (b"had_quant_act_fp8_bc", b"had_quant_act_fp8", b"quant"))
        self.assertEqual(row.n_constraints, 3)
        self.assertEqual([(row.constraints[i].key, row.constraints[i].ival)
                          for i in range(row.n_constraints)],
                         [(b"n", 128), (b"group", 128), (b"dtype", 0)])
        self.assertEqual(row.constraints[2].sval, b"bf16")
        self.assertTrue(row.launch)
        self.assertTrue(row.opd_shape)
        self.assertFalse(row.layout)
        self.assertFalse(row.relayout)
        self.assertFalse(row.scratch)


if __name__ == "__main__":
    unittest.main()
