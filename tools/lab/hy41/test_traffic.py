import unittest

from traffic import COUNTERS, delta


def sample(value):
    rank = dict.fromkeys(COUNTERS, value)
    return {"link": {"world": 3, "ranks": [
        dict(rank, units=512, units_vram=256 + i) for i in range(3)
    ]}}


class Traffic(unittest.TestCase):
    def test_per_rank_deltas(self):
        a, b = sample(8), sample(12)
        b["link"]["ranks"][1].update(routed_resident=9, units_vram=260)
        b["link"]["ranks"][2].update(routed=8, routed_resident=8)
        rows = delta(a, b)
        self.assertEqual([r["hit_pct"] for r in rows], [100, 25, ""])
        self.assertEqual(rows[1]["vram_end"], 260)
        self.assertEqual(rows[1]["stream_bytes"], 4)

    def test_invalid_pairs(self):
        for key, value in (("units", 511), ("ar_calls", 1), ("routed_resident", 20)):
            a, b = sample(2), sample(4)
            b["link"]["ranks"][2][key] = value
            with self.assertRaises(ValueError):
                delta(a, b)
        b["link"]["ranks"].pop()
        with self.assertRaises(ValueError):
            delta(a, b)
