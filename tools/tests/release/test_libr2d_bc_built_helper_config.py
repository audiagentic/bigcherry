"""The built libr2d-bc exports the helper's configuration entry points, and they behave as libr4d's header defines them.

The remote-MoE helper (r3_moe_worker, moe-remote/worker_plugin_config.h) looks up bc_r4d_configure_helper in every kernel library its plan names and refuses to start
without it ("plugin lacks bc_r4d_configure_helper"). gfx1030 lists libr2d-bc then libr2d (archs.yaml); the helper's plan names libr2d-bc. Card-free: the plugin is
loaded through the C ABI; no row runs.

Needs BC_LIBR2D_BC_SO (the built libr2d-bc.so); the component test sets it with BC_REQUIRE_BUILT=1, which makes a missing plugin an error, not a skip."""
import ctypes
import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

SO_ENV = "BC_LIBR2D_BC_SO"


def built():
    path = os.environ.get(SO_ENV)
    if not path or not Path(path).is_file():
        if os.environ.get("BC_REQUIRE_BUILT") == "1":
            raise AssertionError(f"BC_REQUIRE_BUILT is set but {SO_ENV} names no built plugin: {path!r}")
        raise unittest.SkipTest(f"set {SO_ENV} to the built libr2d-bc.so")
    return path


class HelperConfig(unittest.TestCase):
    def test_both_entry_points_are_exported(self):
        lib = ctypes.CDLL(built())
        for name in ("bc_r4d_configure_helper", "bc_r4d_helper_config"):
            self.assertTrue(hasattr(lib, name), f"{name} is not exported")

    def test_the_pins_the_helper_resolves_are_exported(self):
        # r3_moe_worker (moe_remote_gpu.h load_plugin) takes the grouped MoE unit's pins from the first loaded library that exports them
        lib = ctypes.CDLL(built())
        for name in ("r4d_moe_gemm_pin_prefill", "r4d_moe_gemm_pin_down_tile"):
            self.assertTrue(hasattr(lib, name), f"{name} is not exported")

    def test_configure_installs_once_and_validates(self):
        # a fresh process: the setting installs once per library, so each case needs its own load
        script = textwrap.dedent(f"""
            import ctypes, sys
            class Cfg(ctypes.Structure):
                _fields_ = [(n, ctypes.c_uint32) for n in ("struct_size", "native", "fp16", "ahalf", "moe_probe", "refusal_trace")]
            lib = ctypes.CDLL({built()!r})
            lib.bc_r4d_helper_config.restype = ctypes.POINTER(Cfg)
            configure = lib.bc_r4d_configure_helper
            configure.argtypes = [ctypes.POINTER(Cfg)]
            assert not lib.bc_r4d_helper_config(), "configured before any install"
            bad = Cfg(4, 0, 0, 0, 0, 0)
            assert configure(ctypes.byref(bad)) == -1, "a wrong struct_size must be refused"
            bad = Cfg(ctypes.sizeof(Cfg), 2, 0, 0, 0, 0)
            assert configure(ctypes.byref(bad)) == -1, "native 2 must be refused"
            good = Cfg(ctypes.sizeof(Cfg), 1, 1, 0, 0, 1)
            assert configure(ctypes.byref(good)) == 0, "a valid configuration must install"
            got = lib.bc_r4d_helper_config()[0]
            assert (got.native, got.fp16, got.ahalf, got.moe_probe, got.refusal_trace) == (1, 1, 0, 0, 1)
            assert configure(ctypes.byref(good)) == -1, "a second installation must be refused"
        """)
        proc = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr[-800:])


if __name__ == "__main__":
    unittest.main()
