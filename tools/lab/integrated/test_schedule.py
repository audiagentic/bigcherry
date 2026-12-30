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
        local = schedule(text, "inline")
        self.assertIn("routed_tables.dns.swap(w_dns)", local)
        self.assertIn("const auto& w_gu = routed_tables.gu;", local)
        self.assertEqual(local.count("rad_lane_join("), text.count("rad_lane_join("))
        for mode in ("down", "parallel", "early", "routed"):
            graph = schedule(text, mode)
            ops = graph.split("inline void MoeQ::pass_experts(", 1)[1]
            self.assertIn("rows == T && T <= 8", ops)
            self.assertIn("if (shared && !local && !sh_first)", ops)
            self.assertEqual(ops.count("rad_lane_join(c_,"), 2 if mode in ("parallel", "routed") else 0)
            self.assertEqual(ops.count("if (!local && sh_dn_first)"), int(mode != "down"))
            if mode in ("parallel", "routed"):
                ordered = ["rad_lane_join(c_, 0, 1)", "shared_up(", "sh_down.step(",
                           "op_gu, rows", "op_dn, rows", "rad_lane_join(c_, 1, 0)",
                           "bc_remote.merge(", "issue_ar(c_,"]
                offsets = [ops.index(s) for s in ordered]
                self.assertEqual(offsets, sorted(offsets))

            if mode == "routed":
                for name in ("gu", "gus", "dn", "dns"):
                    self.assertEqual(graph.count(f"routed_tables.{name}.swap(w_{name});"), 1)
                    self.assertIn(f"const auto& w_{name} = routed_tables.{name};", ops)
                start = ops.index("sh_down.step(")
                self.assertLess(ops.index("rad_lane(c_, 1)", start), ops.index("op_gu, rows"))
                self.assertIn("rad_lane(c_, 0) < 0 || rad_lane_join(c_, 1, 0)", ops)
