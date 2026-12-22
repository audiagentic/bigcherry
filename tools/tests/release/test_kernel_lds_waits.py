"""No kernel of our built libraries lets an LDS store reach a workgroup barrier unretired (lab/radiance/lds_check.py).

A component's built-plugin test run names its library in BC_LDS_SO (and the ROCm llvm directory in BC_LLVM_BIN).
"""
import os
import unittest
from pathlib import Path

from lab.radiance import lds_check


class BuiltLdsWaitTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("BC_LDS_SO"), "set by a component's built-plugin test run")
    def test_every_kernel_with_a_barrier_retires_its_lds_stores_first(self):
        barriers, found = lds_check.check(Path(os.environ["BC_LDS_SO"]))
        self.assertGreater(barriers, 0, "no kernel with a barrier was read: nothing was checked")
        self.assertEqual(found, {})


if __name__ == "__main__":
    unittest.main()
