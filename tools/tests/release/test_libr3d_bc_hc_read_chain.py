"""RCS29: hc_read_e4m3_bc chains like the libr4d row it replaces (libr3's answers 2; Qwen4's decode selects the row on every layer). Measured: Qwen4 IQR-V4 tp2, A B B A,
chain 0 against 2: decode 253.0 -> 263.8 tok/s, text identical (docs/evidence/2026-12-08-rcs29-hc-read-chain)."""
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
    def test_registry_answers_two_for_the_hc_read_row_only_by_identity(self):
        reg = (BC / "registry.cpp").read_text(encoding="utf-8")
        chain = reg.split("rad_kernel_chain")[1]
        self.assertIn("k == &kHcReadRow || k == &kLogitsI8Row ? 2", chain)   # libr4d's logits_gemm_i8 is a chain row (RUM45)
        self.assertNotIn("kHadRow", chain)

    @_skip_unless(SO, "no built plugin: set BC_LIBR3D_BC_SO to the built libr3d-bc.so")
    def test_built_plugin_chains_hc_read_and_no_other_hand_registered_row(self):
        lib = ctypes.CDLL(SO)
        lib.rad_kernel_count.restype = ctypes.c_int
        lib.rad_kernel_at.restype = ctypes.POINTER(Row)
        lib.rad_kernel_at.argtypes = [ctypes.c_int]
        lib.rad_kernel_chain.restype = ctypes.c_int
        lib.rad_kernel_chain.argtypes = [ctypes.c_int]
        by = {lib.rad_kernel_at(i)[0].name.decode(): lib.rad_kernel_chain(i) for i in range(lib.rad_kernel_count())}
        self.assertEqual(by["hc_read_e4m3_bc"], 2)
        self.assertEqual(by["logits_gemm_i8_bc"], 2)
        for n in ("had_quant_act_fp8_bc", "gemm_nt_q_iq8r_halo_tiled_bc"):
            self.assertEqual(by[n], 0, n)


if __name__ == "__main__":
    unittest.main()
