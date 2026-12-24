"""RUM32 D2-4: the libraries archs.yaml lists for gfx1030 (libr2d-bc, then upstream's libr2d) answer every operation the remote-MoE helper selects, with libr2 gone.

Card-free: the built plugins are listed through the C ABI (rows are read, nothing launches). The operations are the helper's own select_row / first_layout_row calls
(moe-remote/moe_remote_gpu.h); a name the helper asks for that no listed library supplies fails here, not at the first token of a served layout."""
import ctypes
import os
import re
import unittest
from pathlib import Path

from bigcherry.core import paths

ARCHS = paths.REPO_ROOT / "engines" / "radiance" / "archs.yaml"
HELPER = paths.REPO_ROOT / "engines" / "radiance" / "components" / "moe-remote" / "moe_remote_gpu.h"
HELPER_OPS = ("moe_gemm_q", "had_quant_act_fp8", "had_quant_act_i8g")


def listed(arch):
    text = ARCHS.read_text(encoding="utf-8")
    block = re.search(r"^  %s:\n((?:    .*\n)+)" % arch, text, flags=re.M).group(1)
    return re.search(r"plugins: \[(.*?)\]", block).group(1).replace('"', "").replace(" ", "").split(",")


class Gfx1030(unittest.TestCase):
    def test_listed_libraries_are_the_two_and_not_libr2(self):
        self.assertEqual(listed("gfx1030"), ["libr2d-bc.so", "libr2d.so"])

    def test_helper_asks_for_these_operations(self):
        text = HELPER.read_text(encoding="utf-8")
        asked = set(re.findall(r'select_row\("([a-z0-9_]+)"', text))
        self.assertEqual(asked, set(HELPER_OPS))

    def test_the_plugin_the_helper_plan_names_exports_its_configuration_entry(self):
        # r3_moe_worker (moe-remote/worker_plugin_config.h) configures every plugin its plan names through bc_r4d_configure_helper and stops without it
        path = os.environ.get("BC_LIBR2D_BC_SO")
        if not path or not Path(path).is_file():
            self.assertFalse(os.environ.get("BC_REQUIRE_BUILT") == "1", "BC_REQUIRE_BUILT is set but BC_LIBR2D_BC_SO names no built plugin")
            self.skipTest("set BC_LIBR2D_BC_SO to the built plugin")
        lib = ctypes.CDLL(path)
        self.assertTrue(hasattr(lib, "bc_r4d_configure_helper"), "libr2d-bc lacks bc_r4d_configure_helper: the gfx1030 helper cannot start")
        # and the pins the worker resolves from the first loaded library that exports them (upstream's libr2d, listed last, carries none)
        for pin in ("r4d_moe_gemm_pin_prefill", "r4d_moe_gemm_pin_down_tile"):
            self.assertTrue(hasattr(lib, pin), f"libr2d-bc lacks {pin}: the gfx1030 helper cannot start")

    def test_every_operation_is_supplied_by_a_listed_library(self):
        homes = {n: os.environ.get(v) for n, v in (("libr2d-bc.so", "BC_LIBR2D_BC_SO"), ("libr2d.so", "BC_LIBR2D_SO"))}
        if not all(homes.values()) or not all(Path(p).is_file() for p in homes.values()):
            self.assertFalse(os.environ.get("BC_REQUIRE_BUILT") == "1", "BC_REQUIRE_BUILT is set but BC_LIBR2D_BC_SO / BC_LIBR2D_SO name no built plugin")
            self.skipTest("set BC_LIBR2D_BC_SO and BC_LIBR2D_SO to built plugins")

        class Row(ctypes.Structure):
            _fields_ = [("name", ctypes.c_char_p), ("op", ctypes.c_char_p)]

        class Schema(ctypes.Structure):
            _fields_ = [("op", ctypes.c_char_p)]

        served = {}
        declared = set()
        for name in listed("gfx1030"):
            lib = ctypes.CDLL(homes[name])
            lib.rad_kernel_at.restype = ctypes.POINTER(Row)
            lib.rad_kernel_schema_at.restype = ctypes.POINTER(Schema)
            declared.update(lib.rad_kernel_schema_at(i)[0].op.decode() for i in range(lib.rad_kernel_schema_count()))
            for i in range(lib.rad_kernel_count()):
                row = lib.rad_kernel_at(i)[0]
                served.setdefault(row.op.decode(), []).append((name, row.name.decode()))
        # the loader refuses a row whose op no loaded plugin declares a schema for: every listed row's op is declared by a listed library
        self.assertEqual(sorted(set(served) - declared), [], "ops with a row but no schema in the listed gfx1030 libraries")
        for op in (*HELPER_OPS, "moe_scatter", "moe_gather", "gated_had_quant_fp8"):
            self.assertIn(op, served, f"no listed gfx1030 library has a row for {op}")
        # the override library supplies the helper's quantiser and expert GEMM rows, ahead of anything upstream's library offers for them
        for op in ("moe_gemm_q", "had_quant_act_fp8", "gated_had_quant_fp8"):
            self.assertEqual(served[op][0][0], "libr2d-bc.so", op)


if __name__ == "__main__":
    unittest.main()
