"""The cold helper must not overfill any one dense rank."""
import unittest

from owner_seed import cold, SHAPE


class Ownership(unittest.TestCase):
    def test_interleaving(self):
        histogram = SHAPE.pack(*[512 - i % 512 for i in range(65536)])
        order = SHAPE.unpack(cold(histogram))
        rows = sorted(range(512, 42 * 512), key=order.__getitem__)
        self.assertEqual(len({order[i] for i in rows}), len(rows))
        # Each range contributes its coldest expert in each layer before
        # any one range contributes a second.
        for layer in range(41):
            self.assertEqual([rows[layer + i * 41] % 512 for i in range(3)], [167, 339, 511])
        used = [i % 512 for i in rows[:4422]]
        self.assertEqual([sum(a <= i < b for i in used) for a, b in
                          ((0, 168), (168, 340), (340, 512))], [1476, 1476, 1470])

    def test_pressure_partition(self):
        histogram = SHAPE.pack(*[i % 512 for i in range(65536)])
        order = SHAPE.unpack(cold(histogram, xtx=192))
        ids = sorted(range(512, 42 * 512), key=order.__getitem__)
        self.assertEqual(len(set(order[i] for i in ids)), 41 * 512)
        for layer in range(41):
            self.assertEqual([ids[layer + 41*i] % 512 for i in range(3)], [0, 128, 320])
