"""KSR05: the comparison of the composed kernel list with a layout's stated one, on made-up libraries (no build needed)."""
import unittest

from bigcherry.analysis import kernel_lists

ARCHS = {"gfx1201": {"engine-plugins": ["a.so", "b.so", "spec.so"], "exchange": "x.so", "mailbox": "m.so"}}


def layout(kernels, ranks=1):
    return {"x-bigcherry": {"ranks": [{"arch": "gfx1201", "count": ranks}]}, "server": {"kernels": kernels}}


def lib(*rows, targets=("gfx1201",)):
    return list(rows), set(targets)


class KernelLists(unittest.TestCase):
    def setUp(self):
        self.libraries = {"a": lib(("add", "a_add", 0)), "b": lib(("add", "b_add", 0), ("mul", "b_mul", 0)),
                          "spec": lib(("mtp_couple_verify", "s", 0)), "libref": lib(("add", "ref_add", 1), targets=()),
                          "other_card": lib(("add", "o_add", 0), targets=("gfx1100",))}

    def diff(self, kernels):
        return kernel_lists.differences(layout(kernels), ARCHS, self.libraries)

    def test_the_same_order_is_equal_and_another_card_is_passed_over(self):
        self.assertEqual(self.diff("a,other_card,b,spec,libref"), [])

    def test_an_order_change_and_a_new_op_are_named(self):
        self.assertEqual(self.diff("b,a,spec,libref"), ["gfx1201 add"])
        self.assertEqual(self.diff("a,libref"), ["gfx1201 add", "gfx1201 mul (new)"])

    def test_an_option_gated_op_may_be_newly_offered(self):
        self.assertEqual(self.diff("a,b,libref"), [])

    def test_composed_order_with_two_ranks(self):
        self.assertEqual(kernel_lists.composed_list(layout("a", ranks=2), ARCHS), ["x", "a", "b", "spec", "libref"])


if __name__ == "__main__":
    unittest.main()
