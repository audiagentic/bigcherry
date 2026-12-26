"""Card-free tests for the junction screen."""

import unittest
from itertools import product

from report import read, savings


class ScreenTest(unittest.TestCase):
    shapes = ((1024, 14848), (7424, 1024))

    def setUp(self):
        self.lines = [
            f"m={m} n={n} pad={8 * f} fp32={f} output={y} chain={int(m <= 64)} k=0 next=0"
            for m, n, f, y in product(
                [*range(1, 65), 2048], (256, 6656), range(2), range(2)
            )
        ]
        for chain, m, (k, n) in product(range(2), (1, 8, 32, 64), self.shapes):
            self.lines.append(
                f"m={m} n=6656 pad=0 fp32=1 output=1 chain={chain} k={k} next={n}"
            )
            for i, arm in enumerate("ABBA" * 3):
                self.lines.append(f"pass={i} arm={arm} us={10 + i + 3 * (arm == 'A')}")

    def test_linear_drift_cancels(self):
        cells = read("\n".join(self.lines), self.shapes)
        self.assertEqual(len(cells), 16)
        self.assertEqual({savings(values) for values in cells.values()}, {3})

    def test_missing_check_or_pass(self):
        for lines in (self.lines[1:], self.lines[:-1]):
            with self.assertRaises(ValueError):
                read("\n".join(lines), self.shapes)

    def test_wrong_arm_or_nonfinite(self):
        for bad in ("pass=11 arm=B us=20", "pass=11 arm=A us=nan"):
            with self.assertRaises(ValueError):
                read("\n".join([*self.lines[:-1], bad]), self.shapes)
