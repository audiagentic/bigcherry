"""The E4M3 hc_read and hc_write_read rows answer chain 1, as libr3d's rows of the same names do (GLM11 C1; Qwen4's decode selects them on every layer)."""
import ctypes
import os
import unittest
from pathlib import Path

from bigcherry.core import paths

from tools.tests.release.test_attn_prefill_built_so import _skip_unless
from tools.tests.release.test_libr3d_bc_had_quant_rows import Row

BC = paths.REPO_ROOT / "engines" / "radiance" / "components" / "libr3d-bc"
SO = os.environ.get("BC_LIBR3D_BC_SO")


class HcReadChain(unittest.TestCase):
    def test_registry_takes_the_hc_rows_answer_from_their_table(self):
        reg = (BC / "registry.cpp").read_text(encoding="utf-8")
        chain = reg.split("rad_kernel_chain")[1]
        self.assertIn("bc_hc_chain(k)", chain)
        self.assertNotIn("kHadRow", chain)

    @_skip_unless(SO, "no built plugin: set BC_LIBR3D_BC_SO to the built libr3d-bc.so")
    def test_built_plugin_chains_the_e4m3_hc_rows(self):
        lib = ctypes.CDLL(SO)
        lib.rad_kernel_count.restype = ctypes.c_int
        lib.rad_kernel_at.restype = ctypes.POINTER(Row)
        lib.rad_kernel_at.argtypes = [ctypes.c_int]
        lib.rad_kernel_chain.restype = ctypes.c_int
        lib.rad_kernel_chain.argtypes = [ctypes.c_int]
        by = {lib.rad_kernel_at(i)[0].name.decode(): lib.rad_kernel_chain(i) for i in range(lib.rad_kernel_count())}
        self.assertEqual((by["hc_read_e4m3_bc"], by["hc_write_read_e4m3_bc"], by["hc_read_bf16_bc"]), (1, 1, 0))
        for n in ("had_quant_act_fp8_bc",):
            self.assertEqual(by[n], 0, n)


if __name__ == "__main__":
    unittest.main()
