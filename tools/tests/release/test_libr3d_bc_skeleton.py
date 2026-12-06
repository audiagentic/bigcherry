"""RUM32 stage 1: card-free native IQ8R include, build and export boundary."""
import ctypes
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
    "rad_kernel_at", "rad_kernel_concurrent", "rad_kernel_collective",
    "rad_kernel_chain",
}


class DeclarationTests(unittest.TestCase):
    def test_owned_native_sources_and_coupling(self):
        spec = tomllib.loads((COMP / "component.toml").read_text())
        self.assertEqual(spec["name"], "libr3d-bc")
        self.assertEqual(spec["targets"], ["gfx1100"])
        self.assertEqual(spec["outputs"], ["kernels/libr3d-bc.so"])
        self.assertEqual(spec["build"]["configure"]["RADIANCE_SRC"], "{engine_source}")
        self.assertEqual(spec["coupling"]["upstream-source-globs"],
                         ["libr3d/r3dh_gemm_i8a8.hip", "libr3d/r3dh_i8_layout.cpp"])
        self.assertIn("#include <r3dh_gemm_i8a8.hip>", (COMP / "launcher.hip").read_text())
        self.assertIn("#include <r3dh_i8_layout.cpp>", (COMP / "layout.cpp").read_text())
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

    def test_registered_but_inert_until_stage_two(self):
        engine = tomllib.loads((ROOT / "engines/radiance/engine.toml").read_text())
        self.assertEqual(engine["components"]["libr3d-bc"],
                         "engines/radiance/components/libr3d-bc")
        registry = (COMP / "registry.cpp").read_text()
        self.assertIn("rad_kernel_count(void) { return 0; }", registry)
        self.assertIn("rad_kernel_at(int) { return nullptr; }", registry)
        self.assertIn('RAD_PLUGIN_KERNEL, "libr3d-bc"', registry)
        self.assertIn("RAD_PLUGIN_ABI_LAYOUT_EXPORT", registry)
        self.assertNotIn("RadKernelInfo kRow", registry)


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
    def test_exact_plugin_exports_and_zero_rows(self):
        proc = subprocess.run(["nm", "-D", "--defined-only", str(SO)],
                              capture_output=True, text=True, check=True)
        exported = {line.split()[-1].split("@")[0]
                    for line in proc.stdout.splitlines() if line.split()}
        self.assertEqual(exported, ABI_EXPORTS,
                         "the SO must hide native r3dh functions AND weak HIP template instances")
        lib = ctypes.CDLL(str(SO), mode=ctypes.RTLD_LOCAL)
        lib.rad_kernel_count.restype = ctypes.c_int
        lib.rad_kernel_schema_count.restype = ctypes.c_int
        lib.rad_kernel_at.restype = ctypes.c_void_p
        lib.rad_kernel_at.argtypes = [ctypes.c_int]
        self.assertEqual(lib.rad_kernel_count(), 0)
        self.assertEqual(lib.rad_kernel_schema_count(), 0)
        self.assertFalse(lib.rad_kernel_at(0))
        self.assertFalse(lib.rad_kernel_at(-1))
        lib.rad_plugin_abi_version.restype = ctypes.c_uint32
        self.assertEqual(lib.rad_plugin_abi_version(), 47)


if __name__ == "__main__":
    unittest.main()
