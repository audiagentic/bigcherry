"""RUM32: card-free IQ8R M-banded row and exported ABI boundary."""
import ctypes
import json
import os
import subprocess
import tomllib
import unittest
from pathlib import Path

from bigcherry.core import paths

ROOT = paths.REPO_ROOT
COMP = ROOT / "engines/radiance/components/libr3d-bc"
BUILD = Path(os.environ.get("RUM32_LIBR3D_BC_BUILD", str(ROOT / ".build-rum32-libr3d-bc")))
SO = Path(os.environ.get("RUM32_LIBR3D_BC_SO",
                         str(BUILD / "radiance_home/kernels/libr3d-bc.so")))
ABI_EXPORTS = {
    "rad_plugin_abi_version", "rad_plugin_abi_layout", "rad_plugin_info",
    "rad_kernel_schema_count", "rad_kernel_schema_at", "rad_kernel_count",
    "rad_kernel_at", "rad_kernel_concurrent", "rad_kernel_collective", "rad_plugin_freed",
    "rad_kernel_chain", "rad_plugin_uses_generic",
}
# The moe helper's configuration entry points (RCS29): libr4d's bc_helper_config.h, the symbols libr3 exports for the helper (shim/bc_helper_config.cpp).
HELPER_EXPORTS = {"bc_r4d_configure_helper", "bc_r4d_helper_config", "r4d_moe_gemm_pin_prefill", "r4d_moe_gemm_pin_down_tile"}

# ABI52 RadConstraint and the RadKernelInfo prefix, from rad_types.h/rad_abi.h.
I8A8_UPSTREAM = ["libr4d/r4d_gemm_i8a8.hip", "libr4d/r4d_gemm_8a8_prefill.h", "libr4d/r4d_keyed.hip", "libr4d/r4d_layout.cpp", "libr4d/r4d_args.h"]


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
        ("relayout", ctypes.c_void_p),
    ]


class DeclarationTests(unittest.TestCase):
    def test_owned_native_sources_and_coupling(self):
        spec = tomllib.loads((COMP / "component.toml").read_text())
        self.assertEqual(spec["name"], "libr3d-bc")
        self.assertEqual(spec["targets"], ["gfx1100"])
        self.assertEqual(spec["outputs"], ["kernels/libr3d-bc.so"])
        self.assertEqual(spec["build"]["configure"]["RADIANCE_SRC"], "{engine_source}")
        self.assertEqual(spec["coupling"]["upstream-source-globs"],
                         ["arch/mistrallarge5/mistrallarge5.cpp", "libr4d/r4d_rows.cpp", "libr3d/r3d_moe_gemm_mxfp4a8.hip", "libr4d/r4d_moe_mxfp4.hip", "libr4d/r4d_gdp.hip", "libr4d/r4d_nemochonk_elem_bf16.hip",
                         "libr4d/r4d_router_sigmoid.hip", "libr4d/r4d_nemotron_bf16.hip", "libr4d/r4d_attn_embed_h64_bf16.hip",
                          "libr4d/r4d_logits_gemm_i8.hip", "libr3d/r3dh_gemm_i8a8.hip", "libhalo/halo_fp8_layout.cpp",
                          "libr3d/r3d_shapes.cpp", "libr3d/r3d_attn_prefill_h256.hip", "libr3d/r3d_attn_decode_h256.hip",
                          "libr4d/r4d_plugin.h", "libr4d/r4d_hc_bf16.hip", "libr4d/r4d_shapes.cpp",
                          "libr4d/r4d_fp8_layout.cpp", "libr4d/r4d_hsimd.cpp", "libr4d/r4d_hsimd_kernels.cpp",
                          *I8A8_UPSTREAM])
        self.assertIn("libr3d/r3d_i8_gemm_rows.h", spec["coupling"]["upstream-files"])
        self.assertIn("#include <libr3d/r3dh_gemm_i8a8.hip>", (COMP / "launcher.hip").read_text())
        self.assertIn("#include <halo_fp8_layout.cpp>", (COMP / "layout.cpp").read_text())
        self.assertFalse((COMP / "r3dh_gemm_i8a8.hip").exists())
        self.assertFalse((COMP / "r3dh_i8_layout.cpp").exists())

        cmake = (COMP / "CMakeLists.txt").read_text()
        self.assertIn("rad_add_plugin(libr3d-bc kernels", cmake)
        self.assertIn("GPU_TARGETS gfx1100", cmake)
        self.assertIn("HIP_VISIBILITY_PRESET hidden", cmake)
        self.assertIn("CXX_VISIBILITY_PRESET hidden", cmake)
        self.assertIn("--version-script=", cmake)
        self.assertNotRegex(cmake, r"v\d+\.\d+\.\d+",
                            "do not hardcode a Radiance version into the build")
        version_map = (COMP / "exports.map").read_text()
        import re
        self.assertEqual(set(re.findall(r"^\s*(rad_\w+);$", version_map, re.M)),
                         ABI_EXPORTS)
        self.assertIn("local:", version_map)

    def test_single_wide_row_derived_from_upstream(self):
        engine = tomllib.loads((ROOT / "engines/radiance/engine.toml").read_text())
        self.assertEqual(engine["components"]["libr3d-bc"],
                         "engines/radiance/components/libr3d-bc")
        registry = (COMP / "registry.cpp").read_text()
        self.assertIn('RAD_PLUGIN_KERNEL, "libr3d-bc"', registry)
        self.assertIn("RAD_PLUGIN_ABI_LAYOUT_EXPORT", registry)
        self.assertIn("kMeasuredTiledMinM = 65", registry)
        self.assertIn("halo_iq8r_tiled_constraints", registry)
        self.assertIn("constraints[kUpstreamMConstraint].ival = kMeasuredTiledMinM", registry)
        self.assertIn("r3d_i8_gemm::halo_iq8r_tiled", registry)
        self.assertIn("halo_iq8r_m16.priority + 1", registry)
        self.assertIn('row.name = "gemm_nt_q_iq8r_halo_tiled_bc"', registry)
        self.assertIn("rad_kernel_count(void) { return kOwnRows + bc_i8a8_row_count() + bc_moe_iqr_row_count() + bc_moe_w4i8_row_count() + bc_attn_prefill_row_count() + bc_attn_gqa8_row_count() + bc_attn_decode_row_count() + bc_attn_h128_gqa8_row_count() + bc_attn_h128_gqa16_row_count() + bc_quant_vit_row_count() + bc_kv_store_row_count() + bc_moe_bf16_row_count() + bc_fused_quant_row_count() + bc_dense_gdn_row_count() + bc_hc_row_count() + bc_collectives_row_count() + bc_moe_helper_row_count() + bc_wfmt_row_count() + bc_ds41_row_count() + bc_w4_gemv_row_count() + bc_iqr_row_count(); }", registry)
        self.assertIn("i == 0 ? &kRow : i == 1 ? &kHcReadRow : i == 2 ? &kLogitsI8Row : moved_row_at(i - kOwnRows)", registry)

    def test_unreached_coverage_rows_are_not_registered(self):
        import json
        coverage = json.loads((ROOT / "docs/evidence/2026-12-11-rum32-d3-0-coverage/matrix.json").read_text())
        tables = "\n".join(p.read_text() for p in COMP.glob("*.cpp"))
        # The coverage matrix reads helper selections from the shipped helper lists; the W4 grouped GEMM is asked for by the recorded
        # helper starts (test_libr3d_bc_op_schemas: every helper list with libr3 swapped declares what its recordings use), so it stays.
        recorded_by_helper_starts = {"moe_gemm_w4a8_bc"}
        # The 8-rank exact all-reduce is no graph's selection but a pairing row: the gfx1100 ranks must issue the same collective instances
        # as the gfx1201 rank (libr4d's row), or a mixed three-rank start refuses (2090.6.0 failed prod measuring without it).
        recorded_by_helper_starts.add("ar_twoshot_8rank_exact_host")
        # The matrix predates this row: the shipped blocks already issue gemm_nt_q_multi at group 128 where a row serves it, and on gfx11
        # none did, so the matrix counted no band. The row now serves them; the matrix row is re-recorded on the next coverage run.
        recorded_by_helper_starts.add("gemm_i8a8_multi_m16_bc")
        # Muse Glimmer (GLM05, after the matrix): its verify of 9 to 16 positions asks attn_paged at q_len up to 16, which only the query-row body serves
        # on gfx1100 (registered under attn_paged, q_len >= 9); no graph recorded before it reached them.
        recorded_by_helper_starts.update({"attn_qrow_h128_gqa8_i8_bc", "attn_qrow_h128_gqa8_bf16kv_bc"})
        for row in coverage["rows"]:
            if row["row"] in recorded_by_helper_starts:
                continue
            if row["graph_bands"] == 0 and row["helper_configs"] == []:
                self.assertNotIn('"' + row["row"] + '"', tables, row["row"])

    def test_wide_row_keeps_upstream_stored_form(self):
        """One weight has one stored form in every band, and the engine refuses a declare that wants two. The wide row keeps upstream
        libr3d's own layout hooks, whose tag (r4d.i8h.w.frag64) is the one libr4d's rows use, so it composes with the M <= 64 rows of
        any list: no kernel order is required (docs/evidence/2026-12-08-rcs29-standalone-list).

        An earlier rule here required libr3d after libr3d-bc, citing a refusal seen in a 27B run with libr3d listed. The identical
        stored form was already on record then (docs/evidence/2026-12-06-rum32-libr3d-iq8r); the cause of that refusal is not recorded.
        """
        registry = (COMP / "registry.cpp").read_text()
        self.assertNotRegex(registry, r"row\.(layout|relayout)\s*=", "the row must keep the upstream hooks")


@unittest.skipUnless(BUILD.is_dir(),
                     "configure RUM32_LIBR3D_BC_BUILD (or local .build-rum32-libr3d-bc) first")
class BuildTests(unittest.TestCase):
    def test_build_target(self):
        proc = subprocess.run(
            ["cmake", "--build", str(BUILD), "--target", "libr3d-bc", "--parallel", "2"],
            capture_output=True, text=True, timeout=600, check=False)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


@unittest.skipUnless(SO.is_file(),
                     "set RUM32_LIBR3D_BC_SO (or configure the local build) to inspect the linked .so")
class SharedObjectTests(unittest.TestCase):
    def test_exact_plugin_exports_and_wide_row(self):
        proc = subprocess.run(["nm", "-D", "--defined-only", str(SO)],
                              capture_output=True, text=True, check=True)
        exported = {line.split()[-1].split("@")[0]
                    for line in proc.stdout.splitlines() if line.split()}
        self.assertEqual(exported, ABI_EXPORTS | HELPER_EXPORTS,
                         "the SO must hide upstream r3dh entry points and weak HIP templates")
        lib = ctypes.CDLL(str(SO), mode=ctypes.RTLD_LOCAL)
        lib.rad_kernel_count.restype = ctypes.c_int
        lib.rad_kernel_schema_count.restype = ctypes.c_int
        lib.rad_kernel_at.restype = ctypes.POINTER(Row)
        lib.rad_kernel_at.argtypes = [ctypes.c_int]
        # Check the complete serving registry, including the Nano rows.
        fixture = Path(__file__).parent / "fixtures/libr3d_bc_row_answers.json"
        count = len(json.loads(fixture.read_text(encoding="utf-8")))
        self.assertEqual(lib.rad_kernel_count(), count)
        self.assertFalse(lib.rad_kernel_at(-1))
        self.assertTrue(lib.rad_kernel_at(count - 1))
        self.assertFalse(lib.rad_kernel_at(count))
        row = lib.rad_kernel_at(0).contents
        self.assertEqual((row.name, row.op, row.family),
                         (b"gemm_nt_q_iq8r_halo_tiled_bc", b"gemm_nt_q", b"gemm"))
        self.assertEqual(row.domain, 0)  # RAD_DOMAIN_DEVICE
        self.assertGreater(row.priority, 70)  # upstream IQ8R m16 row
        self.assertTrue(row.launch)
        self.assertTrue(row.layout)
        self.assertTrue(row.relayout)
        self.assertFalse(row.scratch)
        self.assertEqual(row.n_constraints, 7)
        cons = [(c.key, c.op, c.ival, c.sval)
                for c in (row.constraints[i] for i in range(row.n_constraints))]
        self.assertEqual(cons, [
            (b"dtype", 4, 0, b"i8a8h"),  # RAD_C_IN
            (b"group", 0, 256, None),  # RAD_C_EQ
            (b"M", 2, 65, None),       # RAD_C_GE: rejects 64, admits 65
            (b"K", 2, 256, None),
            (b"K", 3, 256, None),      # RAD_C_DIV
            (b"N", 2, 128, None),
            (b"N", 3, 128, None),
        ])
        # Symbol/constraint-level boundary proof only: the engine's own M-band
        # resolution and real execution remain hardware qualification gates.
        m_floor = next(c[2] for c in cons if c[0] == b"M" and c[1] == 2)
        self.assertFalse(64 >= m_floor)
        self.assertTrue(65 >= m_floor)
        lib.rad_plugin_abi_version.restype = ctypes.c_uint32
        self.assertEqual(lib.rad_plugin_abi_version(), 52)


if __name__ == "__main__":
    unittest.main()
