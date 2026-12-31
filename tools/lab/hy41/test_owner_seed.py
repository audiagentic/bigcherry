"""The cold helper must not overfill any one dense rank."""
import unittest

from helper_seed import seed, warm_fourth
from owner_seed import SHAPE, cold, concentrate, reserve_engine, verify


class Ownership(unittest.TestCase):
    def test_warm_bank(self):
        original = seed()
        before = SHAPE.unpack(original)
        after = SHAPE.unpack(warm_fourth(original))
        self.assertEqual(before[:512], after[:512])
        self.assertEqual(before[42*512:], after[42*512:])
        for layer in range(1, 42):
            start = layer * 512
            self.assertEqual(before[start:start+168], after[start:start+168])
            for offset in (168, 340):
                first = start + offset
                ids = range(first, first + 172)
                self.assertEqual(sorted(before[i] for i in ids), sorted(after[i] for i in ids))
                new = sorted(ids, key=after.__getitem__)[-39:]
                self.assertEqual([i-first for i in new], [*range(7, 64, 8), *range(141, 172)])
        with self.assertRaises(ValueError):
            warm_fourth(bytes(SHAPE.size))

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
        self.assertEqual(len({order[i] for i in ids}), 41 * 512)
        for layer in range(41):
            self.assertEqual([ids[layer + 41*i] % 512 for i in range(3)], [0, 128, 320])

    def test_layer_priority(self):
        histogram = SHAPE.pack(*[512 - i % 512 for i in range(65536)])
        initial = cold(histogram)
        self.assertEqual(concentrate(initial, 41), initial)
        for layers in (10, 16):
            order = SHAPE.unpack(concentrate(initial, layers))
            ids = sorted(range(512, 42 * 512), key=order.__getitem__)
            self.assertEqual([order[i] for i in ids], list(range(41 * 512)))
            picked = ids[:4422]
            self.assertEqual(len({i // 512 for i in picked}), layers)
            for rank, (lo, hi) in enumerate(((0, 168), (168, 340), (340, 512))):
                self.assertEqual([i % 512 for i in ids[rank*layers:(rank+1)*layers]],
                                 [hi - 1] * layers)
                n = sum(lo <= i % 512 < hi for i in picked)
                self.assertLessEqual(abs(n - 1474), layers)
        for count in (0, 42):
            with self.assertRaises(ValueError):
                concentrate(initial, count)
        with self.assertRaises(ValueError):
            concentrate(histogram, 16)

    def test_engine_first_removes_reserved_prefix(self):
        initial = cold(SHAPE.pack(*[i % 512 for i in range(65536)]))
        ids = range(512, 42 * 512)
        for count in (41, 16, 10):
            seed = concentrate(initial, count)
            self.assertEqual(reserve_engine(seed, 0), seed)
            intended = sorted(ids, key=SHAPE.unpack(seed).__getitem__)
            order = SHAPE.unpack(reserve_engine(seed, 3799))
            chosen = sorted(ids, key=order.__getitem__)
            self.assertEqual(chosen[3799:3799 + 4422], intended[:4422])
            self.assertEqual(set(chosen[:3799]), set(intended[-3799:]))
            self.assertEqual(len({i // 512 for i in chosen[3799:8221]}), count)
        for invalid in (-1, 41 * 512):
            with self.assertRaises(ValueError):
                reserve_engine(initial, invalid)

    def test_confirm_final_map(self):
        priority = reserve_engine(cold(SHAPE.pack(*[i % 512 for i in range(65536)])), 2)
        helper = {"count": 2, "experts": [[2, 0], [1, 0]]}
        plan = {"owner_map": {"helpers": [helper]}}
        handoff = {"placement": {"engine_resident_units": 2}}
        manifest = {"spec": {"plan": plan, "handoff": handoff}}
        self.assertEqual(verify(priority, manifest, 2), (2, 2))
        with self.assertRaisesRegex(ValueError, "reservation"):
            verify(priority, manifest, 1)
        for wrong in ([1, 0], [3, 0], [1, 512]):
            helper["experts"][0] = wrong
            with self.assertRaises(ValueError):
                verify(priority, manifest, 2)
