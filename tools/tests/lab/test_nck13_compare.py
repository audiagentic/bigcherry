"""CPU-only numerical checks for the Nano trace reader."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "trace comparison requires numpy")
class TraceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[2] / "lab/radiance/nck13_compare.py"
        spec = importlib.util.spec_from_file_location("compare", source)
        cls.trace = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.trace)

    def test_bf16_even_ties(self):
        bits = np.array([0x3F808000, 0x3F818000, 0xBF818000, 0x3F807FFF], dtype="<u4")
        rounded = self.trace.round_bf16(bits.view("<f4"))
        self.assertEqual(
            rounded.view("<u4").tolist(),
            [0x3F800000, 0x3F820000, 0xBF820000, 0x3F800000],
        )

    def test_signed_difference(self):
        a = np.array([[1], [-128]], dtype=np.int8)
        b = np.array([[1], [127]], dtype=np.int8)
        result = self.trace.diff(a, b)
        self.assertEqual(result["first_row"], 1)
        self.assertGreater(result["relative_l2"], 1.99)
        self.assertIsNone(self.trace.diff(a, a)["first_row"])
        with self.assertRaises(ValueError):
            self.trace.diff(a, b.T)

    def test_margin_requires_consistent_membership(self):
        scores = np.zeros((3, 3))
        bias = np.array([[0, 0.125, 0.25]])
        ids = np.array([[1, 2], [2, 1], [2, 0]])
        self.assertEqual(self.trace.margins(scores, bias, ids), [0.125, 0.125, None])
        for bad in (-1, 3, 2):
            ids[0, 0] = bad
            with self.assertRaises(ValueError):
                self.trace.margins(scores, bias, ids)

    def test_reject_corrupt_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "r1-00-scales.raw"
            for size, value in ((31, 0), (32, np.nan), (33, 0)):
                np.full(size, value, dtype="<f4").tofile(path)
                with self.assertRaises(ValueError):
                    self.trace.read(root, 1, 0, "scales", 1)
