"""RUM32: card-free checks of libr3d-bc's sources, coupling and exported ABI boundary."""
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

I8A8_UPSTREAM = ["libr4d/r4d_gemm_i8a8.hip", "libr4d/r4d_gemm_8a8_prefill.h", "libr4d/r4d_keyed.hip", "libr4d/r4d_layout.cpp", "libr4d/r4d_args.h"]


class DeclarationTests(unittest.TestCase):
    def test_owned_native_sources_and_coupling(self):
        spec = tomllib.loads((COMP / "component.toml").read_text())
        self.assertEqual(spec["name"], "libr3d-bc")
        self.assertEqual(spec["targets"], ["gfx1100"])
        self.assertEqual(spec["outputs"], ["kernels/libr3d-bc.so"])
        self.assertEqual(spec["build"]["configure"]["RADIANCE_SRC"], "{engine_source}")
        self.assertEqual(spec["coupling"]["upstream-source-globs"],
                         ["libgeneric/gen_qkv_norm_rope.hip", "arch/mistrallarge5/mistrallarge5.cpp", "libr4d/r4d_rows.cpp", "libr3d/r3d_moe_gemm_mxfp4a8.hip", "libr4d/r4d_moe_mxfp4.hip", "libr4d/r4d_gdp.hip", "libr4d/r4d_nemochonk_elem_bf16.hip",
                         "libr4d/r4d_router_sigmoid.hip", "libr4d/r4d_nemotron_bf16.hip", "libr4d/r4d_attn_embed_h64_bf16.hip",
                          "libhalo/halo_fp8_layout.cpp",
                          "libr3d/r3d_shapes.cpp", "libr3d/r3d_attn_prefill_h256.hip", "libr3d/r3d_attn_decode_h256.hip",
                          "libr4d/r4d_plugin.h", "libr4d/r4d_hc_bf16.hip", "libr4d/r4d_shapes.cpp",
                          "libr4d/r4d_fp8_layout.cpp", "libr4d/r4d_hsimd.cpp", "libr4d/r4d_hsimd_kernels.cpp",
                          *I8A8_UPSTREAM])
        self.assertFalse((COMP / "launcher.hip").exists())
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

    def test_the_registry_counts_its_own_rows_and_every_table(self):
        engine = tomllib.loads((ROOT / "engines/radiance/engine.toml").read_text())
        self.assertEqual(engine["components"]["libr3d-bc"], "engines/radiance/components/libr3d-bc")
        registry = (COMP / "registry.cpp").read_text()
        self.assertIn('RAD_PLUGIN_KERNEL, "libr3d-bc"', registry)
        self.assertIn("RAD_PLUGIN_ABI_LAYOUT_EXPORT", registry)
        self.assertIn("moved_row_at(i - kOwnRows)", registry)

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
    def test_exact_plugin_exports_and_row_count(self):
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
        lib.rad_plugin_abi_version.restype = ctypes.c_uint32
        self.assertEqual(lib.rad_plugin_abi_version(), 53)


if __name__ == "__main__":
    unittest.main()
