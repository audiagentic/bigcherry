"""The pointer trace must be complete and must not expose addresses."""
import unittest

from watch_summary import summarize


class Summary(unittest.TestCase):
    def setUp(self):
        self.lines = [
            f"HYWATCH rank={rank} op={width} width={width} routes=144 live=53 covered=144 "
            "table=0x4700 allocation=111 moved=3 stale=0 changed=0 unknown=2 outside=1"
            for rank in (1, 2) for width in (1536, 3072)
        ]

    def test_report_unknown_spans_and_partial_groups(self):
        counts = summarize(self.lines * 2)
        self.assertEqual(counts[2, 3072]["slots"], 288)
        self.assertEqual(counts[1, 1536]["live"], 106)
        self.assertEqual(counts[2, 1536]["unknown"], 4)
        self.assertEqual(counts[1, 3072]["outside"], 2)
        self.assertNotIn("4700", str(counts))

    def test_reject_incomplete_or_mismatched(self):
        for lines in ([], self.lines[:3], self.lines + ["HYWATCH invalid"]):
            with self.assertRaises(ValueError):
                summarize(lines)
        for key, value in (("live", 145), ("changed", 1), ("stale", 1),
                           ("table", "0x4701"), ("covered", 143)):
            bad = " ".join(f"{key}={value}" if s.startswith(key + "=") else s
                           for s in self.lines[0].split())
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize(self.lines + [bad])
