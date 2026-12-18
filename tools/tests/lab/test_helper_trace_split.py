"""Card-free check of the helper trace reducer (tools/lab/radiance/helper_trace_split.py)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "lab" / "radiance"))

import helper_trace_split as h  # noqa: E402


def line(layer: int, enter: int, local: float, wait: float, gpu: float) -> str:
    return (f"TRACE,lane,0,seq,1,layer,{layer},rows,1,routes,8,local_us,{local},wait_us,{wait},"
            f"helper_gpu_us,{gpu},enter,{enter},wall_ns,5,act_us,0.00,gemm_us,0.00,write_us,0.00\n")


class HelperTraceSplitTests(unittest.TestCase):
    def test_parse_rejects_other_lines_and_missing_stamps(self) -> None:
        self.assertIsNone(h.parse_trace("r3_moe_worker: ready\n"))
        self.assertIsNone(h.parse_trace("TRACE,lane,0,layer,3\n"))
        self.assertIsNone(h.parse_trace(line(3, 0, 1, 2, 3)))

    def test_pairs_on_enter_and_splits_round_trip_from_slowest(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d, "h0.log"), Path(d, "h1.log")
            # step 100: helper 0 serves in 30 us, helper 1 in 50 us; engine waited 60 us after 20 us of local work.
            a.write_text("noise\n" + line(5, 100, 20, 55, 30) + line(5, 200, 20, 40, 30))
            b.write_text(line(5, 100, 20, 60, 50) + line(6, 300, 20, 10, 5))
            s = h.summarise([h.read_helper(a), h.read_helper(b)])
        self.assertEqual(s["steps"], 3)
        self.assertEqual(s["paired_steps"], 1)
        self.assertEqual(s["engine_wait_us"]["p50"], 60)
        self.assertEqual(s["helper_spread_us"]["p50"], 5)
        self.assertEqual(s["helpers"]["0"]["round_trip_us_p50"], 45)
        self.assertEqual(s["helpers"]["1"]["round_trip_us_p50"], 30)
        self.assertEqual(s["helpers"]["1"]["slowest_share"], 1.0)
        self.assertIn("round_trip_p50", h.render(s))

    def test_one_helper_counts_every_step(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            a = Path(d, "h0.log")
            a.write_text(line(5, 100, 20, 60, 50) + line(6, 200, 20, 40, 30))
            s = h.summarise([h.read_helper(a)])
        self.assertEqual(s["paired_steps"], 2)
        self.assertEqual(s["engine_wait_us"]["p50"], 60)
        self.assertEqual(s["helpers"]["0"]["round_trip_us_p50"], 30)
        self.assertEqual(s["helper_spread_us"]["p50"], 0)

    def test_no_trace_lines_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "h.log")
            p.write_text("nothing\n")
            self.assertEqual(h.main([str(p)]), 1)


if __name__ == "__main__":
    unittest.main()
