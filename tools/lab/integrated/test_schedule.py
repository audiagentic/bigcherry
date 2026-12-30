"""Schedule guards and expected ordering in a composed MoeQ header."""

import os
import unittest
from pathlib import Path

from schedule import schedule


class Schedule(unittest.TestCase):
    def test_refuses_drift(self):
        for mode in ("down", "parallel", "early", "bad"):
            with self.assertRaises(ValueError):
                schedule("", mode)
        self.assertEqual(schedule("original", "native"), "original")

    @unittest.skipUnless(os.getenv("ENG33_SOURCE"), "requires composed 2.14 graph")
    def test_graph(self):
        text = (Path(os.environ["ENG33_SOURCE"]) / "arch/common/rad_block_moe_q.h").read_text()
        for mode in ("down", "parallel", "early"):
            graph = schedule(text, mode)
            ops = graph.split("inline void MoeQ::pass_experts(", 1)[1]
            self.assertIn("rows == T && T <= 8", ops)
            self.assertIn("if (shared && !local && !sh_first)", ops)
            self.assertEqual(ops.count("rad_lane_join(c_,"), 2 if mode == "parallel" else 0)
            self.assertEqual(ops.count("if (!local && sh_dn_first)"), int(mode != "down"))
            if mode == "parallel":
                ordered = ["rad_lane_join(c_, 0, 1)", "shared_up(", "sh_down.step(",
                           "op_gu, rows", "op_dn, rows", "rad_lane_join(c_, 1, 0)",
                           "bc_remote.merge(", "issue_ar(c_,"]
                offsets = [ops.index(s) for s in ordered]
                self.assertEqual(offsets, sorted(offsets))
