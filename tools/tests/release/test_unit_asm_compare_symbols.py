"""tools/lab/radiance/unit_asm_compare.py --symbol: the per-kernel-symbol compare (RCS29 S11) separates a kernel that differs from kernels that match, ignores line
tables and the per-module cuid symbol, and fails a pattern that matches nothing."""
import sys
import unittest

from bigcherry.core import paths

sys.path.insert(0, str(paths.REPO_ROOT / "tools" / "lab" / "radiance"))
import unit_asm_compare as ua  # noqa: E402


def asm(cuid, body_b="\tv_add_u32 v0, v1, v2", loc=1):
    return ua.normalise(
        "\t.file\t\"x\"\n"
        "\t.globl\t_Z8a_kernelv ; -- Begin function _Z8a_kernelv\n_Z8a_kernelv:\n\t.loc 1 %d 0\n\ts_endpgm\n"
        "\t.globl\t_Z8b_kernelv ; -- Begin function _Z8b_kernelv\n_Z8b_kernelv:\n%s\n\ts_endpgm\n"
        "\t.type\t__hip_cuid_%s,@object\n\t.section\t.bss.__hip_cuid_%s,\"aw\",@nobits\n" % (loc, body_b, cuid, cuid))


class SymbolCompare(unittest.TestCase):
    def test_identical_symbols_pass_despite_cuid_and_line_table(self):
        report, ok = ua.compare_symbols(asm("aaaa", loc=1), asm("bbbb", loc=9), ["a_kernel", "b_kernel"])
        self.assertTrue(ok, report)

    def test_a_differing_kernel_fails_only_its_pattern(self):
        report, ok = ua.compare_symbols(asm("aaaa"), asm("aaaa", body_b="\tv_sub_u32 v0, v1, v2"), ["a_kernel", "b_kernel"])
        self.assertFalse(ok)
        self.assertIn("a_kernel: 1 symbols, 1 identical, 0 differ", report)
        self.assertIn("b_kernel: 1 symbols, 0 identical, 1 differ", report)

    def test_a_pattern_matching_nothing_fails(self):
        _, ok = ua.compare_symbols(asm("aaaa"), asm("aaaa"), ["no_such_kernel"])
        self.assertFalse(ok)

    def test_a_symbol_only_one_build_has_fails(self):
        base = asm("aaaa")
        _, ok = ua.compare_symbols(base, [l for l in base if "b_kernel" not in l], ["b_kernel"])
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
