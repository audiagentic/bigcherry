"""Check per-agent cross-queue interval intersection without a GPU."""

import importlib.util
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "lab/radiance/nck14_overlap.py"
spec = importlib.util.spec_from_file_location("overlap", SOURCE)
overlap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(overlap)


def event(name, start, end, q="A", agent="0"):
    return {
        "Agent_Id": agent,
        "Queue_Id": q,
        "Kernel_Name": name,
        "Start_Timestamp": start,
        "End_Timestamp": end,
    }


class Timeline(unittest.TestCase):
    def test_union_per_agent(self):
        events = [
            event("gemm_i8a8", 5, 10),
            event("ar_twoshot", 0, 8, "B"),
            event("ar_twoshot", 7, 9, "C"),
            event("ar_twoshot", 9, 12),
            event("gemm_i8a8", 10, 16, "A", "1"),
            event("ar_twoshot", 0, 10, "B", "1"),
        ]
        data = overlap.measure(events[::-1])
        self.assertEqual(data["0"]["concurrent_ms"], 4e-6)
        self.assertEqual(data["0"]["reduce_ms"], 12e-6)
        self.assertEqual(data["1"]["concurrent_ms"], 0)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            overlap.measure([event("gemm_i8a8", 1, 4)])
        with self.assertRaises(ValueError):
            overlap.union([(10, 9)])
