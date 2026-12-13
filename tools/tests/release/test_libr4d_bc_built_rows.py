"""The built libr4d-bc.so's row table and hook contract (read from the library, no card; BC_LIBR4D_BC_SO).

Pinned from the previous IQR overlay plugin's own table (the migration qualification compared the two) plus the quantiser row: six rows, the quantiser first, the five IQR rows
with their priorities, constraints and which hooks they carry, concurrency and chain answers, and the exports.
"""
import ctypes
import os
import unittest
from pathlib import Path

from tools.tests.release.test_libr4d_bc_iqr_rows import rows

SO = os.environ.get("BC_LIBR4D_BC_SO")
REQUIRE = os.environ.get("BC_REQUIRE_BUILT") == "1"

NO_HOOKS = dict.fromkeys(("tunables", "tune_valid", "init", "fini", "launch", "scratch", "layout", "relayout", "opd_shape", "unrelayout", "replaces"), False)


def hooks(*on):
    return {**NO_HOOKS, **dict.fromkeys(on, True)}


# name: (op, priority, constraints as (key, op, int, str), hooks that are set, concurrent)
EXPECTED = [
    ("had_quant_act_fp8_bc", "had_quant_act_fp8", 50, [("dtype", 4, 0, "bf16"), ("group", 0, 128, ""), ("n", 3, 128, "")], hooks("launch", "opd_shape"), 1),
    ("bc_embed_lookup_iqr", "embed_lookup", 60, [("dtype", 4, 0, "bf16")], hooks("launch", "layout", "relayout", "opd_shape"), 0),
    ("bc_logits_gemm_vocab_iqr", "logits_gemm_vocab", 70, [("dtype", 4, 0, "bf16"), ("n_embd", 3, 256, "")],
     hooks("launch", "scratch", "layout", "relayout", "unrelayout"), 0),
    ("bc_gemm_iqr_nt_m64", "gemm_nt_q", 90, [("K", 3, 256, ""), ("M", 1, 64, ""), ("N", 3, 16, ""), ("dtype", 4, 0, "i8a8 i8a8h"), ("group", 0, 128, "")],
     hooks("launch", "scratch", "layout", "relayout", "unrelayout"), 0),
    ("bc_gemm_iqr_gated", "gemm_nt_q_gated", 80,
     [("K", 3, 256, ""), ("M", 1, 16, ""), ("N", 3, 256, ""), ("act", 4, 0, "silu"), ("dtype", 4, 0, "i8a8h"), ("group", 0, 128, "")],
     hooks("launch", "scratch", "layout", "relayout", "unrelayout", "replaces"), 0),
    ("bc_gemm_iqr_tiled", "gemm_nt_q", 70, [("K", 3, 256, ""), ("N", 3, 128, ""), ("dtype", 4, 0, "i8a8 i8a8h"), ("group", 0, 128, "")],
     hooks("launch", "scratch", "layout", "relayout", "unrelayout"), 0),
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

    def test_six_rows_in_order(self):
        self.assertEqual([r["name"] for r in self.rows], [e[0] for e in EXPECTED])

    def test_each_row_is_pinned(self):
        for got, (name, op, priority, constraints, on, concurrent) in zip(self.rows, EXPECTED):
            with self.subTest(row=name):
                self.assertEqual((got["op"], got["priority"], got["constraints"], got["hooks"], got["concurrent"], got["chain"]),
                                 (op, priority, constraints, on, concurrent, 0))
                self.assertEqual((got["domain"], got["n_tunables"], got["capabilities"]), (0, 0, 0))

    def test_exports_keep_the_keyed_cleanup_and_hide_upstream_symbols(self):
        lib = ctypes.CDLL(str(need_so()), mode=ctypes.RTLD_LOCAL)
        for required in ("rad_plugin_freed", "rad_kernel_count", "rad_kernel_at", "rad_kernel_concurrent", "rad_kernel_chain", "rad_plugin_info"):
            self.assertTrue(hasattr(lib, required), required)
        for hidden in ("r4d_quant_act_fp8_bc", "r4d_shape_quant_act_fp8", "r4d_dispatch_log"):
            self.assertFalse(hasattr(lib, hidden), f"{hidden} must not be exported")

if __name__ == "__main__":
    unittest.main()
