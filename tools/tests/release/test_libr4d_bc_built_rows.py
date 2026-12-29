"""The built libr4d-bc.so's row table and hook contract (read from the library, no card; BC_LIBR4D_BC_SO).

Pinned from the previous IQR overlay plugin's own table (the migration qualification compared the two) plus the quantiser row and the owned W4 Gemv and IQ8R rows: the quantiser
first, the IQR rows, then the Gemv and IQ8R rows and the packed store and attention rows, with their priorities, constraints and which hooks they carry, concurrency and chain answers, and the exports.
"""
import ctypes
import os
import unittest
from pathlib import Path

from tools.lab.radiance import wave_scan
from tools.tests.release.built_rows import FUSED_B16_SHAPE_PARAMS, helper_w4_selection, operand_shape
from tools.tests.release.test_libr4d_bc_iqr_rows import Info, rows

SO = os.environ.get("BC_LIBR4D_BC_SO")
REQUIRE = os.environ.get("BC_REQUIRE_BUILT") == "1"

NO_HOOKS = dict.fromkeys(("tunables", "tune_valid", "init", "fini", "launch", "scratch", "layout", "relayout", "opd_shape", "unrelayout", "replaces"), False)


def hooks(*on):
    return {**NO_HOOKS, **dict.fromkeys(on, True)}


GLIMMER = [("block_size", 0, 16, ""), ("causal", 0, 1, ""), ("gqa", 0, 16, ""), ("head_dim", 0, 128, ""),
           ("kv_dtype", 4, 0, "bf16_i8"), ("q_dtype", 4, 0, "bf16")]

# name: (op, priority, constraints as (key, op, int, str), hooks that are set, concurrent)
EXPECTED = [
    ("had_quant_act_fp8_bc", "had_quant_act_fp8", 50, [("dtype", 4, 0, "bf16"), ("group", 0, 128, ""), ("n", 3, 128, "")], hooks("launch", "opd_shape"), 1),
    ("bc_gemm_iqr_nt_m64", "gemm_nt_q", 90, [("K", 3, 256, ""), ("M", 1, 64, ""), ("N", 3, 16, ""), ("dtype", 4, 0, "i8a8 i8a8h"), ("group", 0, 128, "")],
     hooks("launch", "scratch", "layout", "relayout", "unrelayout"), 0),
    ("bc_gemm_iqr_tiled", "gemm_nt_q", 70, [("K", 3, 256, ""), ("N", 3, 128, ""), ("dtype", 4, 0, "i8a8 i8a8h"), ("group", 0, 128, "")],
     hooks("launch", "scratch", "layout", "relayout", "unrelayout"), 0),
    # the owned W4 Gemv row over libr4d's moe_gemm_w4a8 (RUM26 S3c): priority one above the base's, any M (launch() takes the band per call)
    ("moe_gemm_w4a8_gemv_bc", "moe_gemm_q", 51,
     [("K", 3, 128, ""), ("M", 2, 1, ""), ("N", 3, 256, ""), ("dtype", 4, 0, "w4nl64a8h"), ("group", 0, 128, ""), ("n_expert", 1, 512, ""),
      ("n_expert", 2, 1, ""), ("top_k", 1, 16, ""), ("top_k", 2, 1, "")],
     hooks("launch", "scratch", "layout", "relayout", "unrelayout"), 1),
    # libr4d's gemm_iq8r_nt_m16 over the unit as rewritten here (no spills above 32 tokens)
    ("gemm_iq8r_nt_m16_bc", "gemm_nt_q", 60, [("K", 3, 256, ""), ("M", 1, 64, ""), ("N", 3, 16, ""), ("dtype", 4, 0, "i8a8h"), ("group", 0, 256, "")],
     hooks("launch", "scratch", "layout", "relayout", "unrelayout"), 1),
    # GLM15: the fused q/k norm, rotary and packed 16/8 store at head size 128
    ("qkv_norm_rope_kv_store_h128_b16i8_bc", "qkv_norm_rope_kv_store", 50,
     [("block_size", 2, 1, ""), ("dtype", 4, 0, "bf16"), ("head_dim", 0, 128, ""), ("kv_dtype", 4, 0, "bf16_i8")], hooks("launch", "opd_shape"), 1),
    ("attn_prefill_h128_gqa16_b16i8_bc", "attn_paged", 60,
     GLIMMER + [("q_len", 2, 9, ""), ("window", 0, 0, "")], hooks("launch", "opd_shape", "scratch"), 1),
    ("attn_decode_h128_gqa16_b16i8_bc", "attn_paged", 70,
     GLIMMER + [("q_len", 1, 8, ""), ("window", 0, 0, "")], hooks("launch", "opd_shape", "scratch", "tunables"), 1),
    ("attn_window_h128_gqa16_b16i8kv_bc", "attn_paged", 50, GLIMMER + [("window", 2, 1, "")], hooks("launch", "opd_shape", "scratch"), 1),
    ("attn_decode_h128_gqa16w_b16i8kv_bc", "attn_paged", 70,
     GLIMMER + [("q_len", 1, 16, ""), ("window", 2, 1, "")], hooks("launch", "opd_shape", "scratch", "tunables"), 1),
    ("gemm_iq8r_tiled_bc", "gemm_nt_q", 40,
     [("K", 3, 256, ""), ("N", 3, 128, ""), ("dtype", 4, 0, "i8a8h"), ("group", 0, 256, "")],
     hooks("launch", "layout", "relayout", "unrelayout"), 1),
]


def need_so() -> Path:
    if not SO:
        if REQUIRE:
            raise AssertionError("BC_LIBR4D_BC_SO is required when BC_REQUIRE_BUILT=1")
        raise unittest.SkipTest("set BC_LIBR4D_BC_SO to the built libr4d-bc.so")
    return Path(SO)


class BuiltRowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = rows(need_so())

    def test_rows_in_order(self):
        self.assertEqual([r["name"] for r in self.rows], [e[0] for e in EXPECTED])

    def test_each_row_is_pinned(self):
        for got, (name, op, priority, constraints, on, concurrent) in zip(self.rows, EXPECTED):
            with self.subTest(row=name):
                chain = 2 if name in ("moe_gemm_w4a8_gemv_bc", "gemm_iq8r_nt_m16_bc", "qkv_norm_rope_kv_store_h128_b16i8_bc",
                                       "attn_decode_h128_gqa16_b16i8_bc", "attn_window_h128_gqa16_b16i8kv_bc",
                                       "attn_decode_h128_gqa16w_b16i8kv_bc") else 0   # libr4d's answers for the rows they stand in front of
                self.assertEqual((got["op"], got["priority"], got["constraints"], got["hooks"], got["concurrent"], got["chain"]),
                                 (op, priority, constraints, on, concurrent, chain))
                self.assertEqual((got["domain"], got["n_tunables"], got["capabilities"]),
                                 (0, int(name in ("attn_decode_h128_gqa16_b16i8_bc", "attn_decode_h128_gqa16w_b16i8kv_bc")), int(name == "attn_prefill_h128_gqa16_b16i8_bc")))

    def test_the_helpers_w4_selection_takes_the_gemv_row(self):
        rows_ = [(r["name"], r["priority"], r["constraints"]) for r in self.rows if r["op"] == "moe_gemm_q"]
        self.assertEqual(helper_w4_selection(rows_), {"gu": "moe_gemm_w4a8_gemv_bc", "dn": "moe_gemm_w4a8_gemv_bc"})

    def test_the_fused_packed_store_describes_a_packed_cache(self):
        """Operand 7 is the cache: U8 rows of 392 bytes, not the 2 * head_dim elements of the unpacked forms."""
        lib = ctypes.CDLL(str(need_so()), mode=ctypes.RTLD_LOCAL)
        lib.rad_kernel_at.restype = ctypes.POINTER(Info)
        lib.rad_kernel_at.argtypes = [ctypes.c_int]
        row = next(lib.rad_kernel_at(i)[0] for i in range(lib.rad_kernel_count())
                   if lib.rad_kernel_at(i)[0].name == b"qkv_norm_rope_kv_store_h128_b16i8_bc")
        dtype, shape = operand_shape(row.opd_shape, FUSED_B16_SHAPE_PARAMS, 7)
        self.assertEqual((dtype, shape[1:]), (9, [2, 16, 392]))

    def test_exports_keep_the_keyed_cleanup_and_hide_upstream_symbols(self):
        lib = ctypes.CDLL(str(need_so()), mode=ctypes.RTLD_LOCAL)
        for required in ("rad_plugin_freed", "rad_kernel_count", "rad_kernel_at", "rad_kernel_concurrent", "rad_kernel_chain", "rad_plugin_info"):
            self.assertTrue(hasattr(lib, required), required)
        for hidden in ("r4d_quant_act_fp8_bc", "r4d_shape_quant_act_fp8", "r4d_dispatch_log"):
            self.assertFalse(hasattr(lib, hidden), f"{hidden} must not be exported")

class RegisterTests(unittest.TestCase):
    def test_the_windowed_row_keeps_eight_waves(self):
        """RUM82: at 193 vector registers Glimmer's prompts are slower by a wave slot; 192 is the most that keeps 8."""
        kernels = wave_scan.library_kernels(need_so())
        found = [value for (mach, symbol), value in kernels.items() if "attn_wmma_kernelILi128ELi16ELi3E" in symbol]
        self.assertEqual(len(found), 1)
        self.assertLessEqual(found[0][0], 192)


if __name__ == "__main__":
    unittest.main()
