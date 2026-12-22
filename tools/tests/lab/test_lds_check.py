"""The LDS-before-barrier check on written listings (the built plugins are checked by test_kernel_lds_waits)."""
import os
import unittest
from pathlib import Path
from unittest import mock

from lab.radiance import lds_check

LOOP = """0000000000001000 <k>:
\ts_waitcnt lgkmcnt(0)                       // 000000001000: BF89FC07
\ts_barrier                                  // 000000001004: BFBD0000
\tds_store_b32 v2, v12                       // 000000001008: D8340000 00000C02
\ts_cbranch_scc0 65532                       // 000000001010: BFA1FFFC <k+0x4>
\ts_endpgm                                   // 000000001014: BFB00000
"""


def findings(text: str) -> list[int]:
    (_, start, body), = lds_check.functions(text.splitlines(keepends=True))
    return lds_check.audit(start, body)


class LdsCheckTests(unittest.TestCase):
    @mock.patch.dict(os.environ, {}, clear=True)
    def test_llvm_bin_requires_explicit_tools_or_sdk(self):
        with self.assertRaisesRegex(ValueError, "BC_LLVM_BIN or ROCM_PATH"):
            lds_check.llvm_bin()
        os.environ["ROCM_PATH"] = "/sdk"
        self.assertEqual(lds_check.llvm_bin(), Path("/sdk/lib/llvm/bin"))
        os.environ["BC_LLVM_BIN"] = "/tools"
        self.assertEqual(lds_check.llvm_bin(), Path("/tools"))

    def test_a_store_carried_over_a_back_edge_to_a_barrier_is_found(self):
        self.assertEqual(findings(LOOP), [0x1004])

    def test_a_back_edge_to_the_wait_is_clean(self):
        self.assertEqual(findings(LOOP.replace("<k+0x4>", "<k>")), [])

    def test_a_partial_wait_retires_the_store_only_when_enough_operations_follow_it(self):
        straight = "".join(line for line in LOOP.splitlines(keepends=True) if "s_cbranch" not in line)
        tail = ("0000000000001000 <k>:\n\tds_store_b32 v2, v12 // 000000001000: D8340000\n"
                "\tds_load_b32 v3, v1 // 000000001008: D8D80000\n\ts_waitcnt lgkmcnt({n}) // 000000001010: BF89FC17\n"
                "\ts_barrier // 000000001014: BFBD0000\n\ts_endpgm // 000000001018: BFB00000\n")
        self.assertEqual(findings(tail.format(n=1)), [])
        self.assertEqual(findings(tail.format(n=2)), [0x1014])
        self.assertEqual(findings(straight), [])

    def test_an_unresolved_branch_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unresolved branch"):
            findings(LOOP.replace("<k+0x4>", "<k+0x400>"))


if __name__ == "__main__":
    unittest.main()
