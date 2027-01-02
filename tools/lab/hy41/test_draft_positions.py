"""Check prefix accounting independently of serving."""
import unittest

import draft_positions


def snapshot(*pairs, start=1):
    return {"started_at": start, "draft_positions": [
        {"reached": reach, "accepted": hit} for reach, hit in pairs]}


class Positions(unittest.TestCase):
    def test_short_windows_and_new_position(self):
        before = snapshot((8, 5))
        after = snapshot((18, 12), (3, 1))
        self.assertEqual(draft_positions.delta(before, after, 3), [(10, 7), (3, 1), (0, 0)])

    def test_empty(self):
        self.assertEqual(draft_positions.delta(snapshot(), snapshot(), 2), [(0, 0)] * 2)

    def test_invalid(self):
        before = snapshot((8, 5))
        for after in (snapshot(), snapshot((8, 5), start=2), snapshot((7, 5)),
                      snapshot((9, 7)), snapshot((10, 6), (2, 1)),
                      snapshot((9, 6), (1, 1), (1, 0))):
            with self.assertRaises(ValueError):
                draft_positions.delta(before, after, 2)
