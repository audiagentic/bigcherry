"""ENG23 T1: the gap kinds of a stamped pass."""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "lab/radiance/stamp_gap_kinds.py"
_SPEC = importlib.util.spec_from_file_location("stamp_gap_kinds", _PATH)
gaps = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gaps)


def line(seq, start, end, play=0, ordered=0, queue=0, kernel="k", records=4, stamped_pass=1):
    return {"pass": str(stamped_pass), "seq": str(seq), "queue": str(queue), "kernel": kernel, "ordered": str(ordered),
            "chained": "0", "start_ns": str(start), "end_ns": str(end), "play": str(play), "records": str(records)}


class GapKinds(unittest.TestCase):
    def test_each_gap_goes_to_its_kind(self):
        rows = [line(0, 0, 10), line(1, 12, 20, ordered=1, kernel="b"), line(2, 23, 30, kernel="o"),
                line(3, 41, 50, play=1, ordered=1, kernel="p")]
        e = gaps.summarise(rows)[4]
        self.assertEqual(e["gaps"], {"between_plays": 11, "barrier": 2, "other": 3})
        self.assertEqual(e["wall"], 50)
        self.assertEqual(e["named"][0], ("between_plays", "p", 11))

    def test_a_longer_dispatch_on_another_queue_covers_the_gap(self):
        rows = [line(0, 0, 100), line(1, 2, 10, queue=1), line(2, 20, 30, queue=1, ordered=1), line(3, 100, 110)]
        e = gaps.summarise(rows)[4]
        self.assertEqual(sum(e["gaps"].values()), 0)

    def test_a_pass_shorter_than_its_tapes_longest_is_left_out(self):
        # record 2 of the tape is no dispatch: two lines is a whole pass, one is a truncated one
        rows = [line(0, 0, 10, records=3), line(1, 12, 20, records=3), line(0, 30, 40, records=3, stamped_pass=2)]
        e = gaps.summarise(rows)[3]
        self.assertEqual((e["passes"], e["left_out"], e["lines"]), (1, 1, 2))


if __name__ == "__main__":
    unittest.main()
