"""Card-free synthetic contracts for ENG14's matched-prefix recorder and estimator."""
import json
import struct
import tempfile
import unittest
from pathlib import Path

import candidate_recall as cr


def step(depth=3, accepted=1):
    draft = [10 + j * 10 for j in range(depth)]
    rows = []
    for j in range(min(depth, accepted + 1)):
        target = draft[j] if j < accepted else draft[j] + 1
        rows.append({"position": j + 1, "draft": draft[j], "target": target,
                         "candidates": [{"token": draft[j], "score": 0.0},
                                     {"token": draft[j] + 1, "score": 1.0}]})
    return {"step": 9, "query_step": 8, "seq": 3, "depth": depth,
                "accepted": accepted, "draft": draft, "positions": rows}


class CandidateRecallTests(unittest.TestCase):
    def test_tree_protects_linear_chain_and_rescues_first_mismatch(self):
        s = step(3, 1)
        cr.validate_step(s)
        self.assertEqual(cr.estimate_tree(s, 3), (1, False))
        self.assertEqual(cr.estimate_tree(s, 7), (2, True))
        self.assertEqual(cr.estimate_tree(s, 15), (2, True))
        self.assertEqual(cr.estimate_tree(s, 31), (2, True))
        self.assertEqual(cr.estimate_tree(step(7, 4), 3), (3, False))

    def test_rejects_unobserved_off_path_rows(self):
        s = step()
        s["positions"].append({"position": 3, "draft": 30, "target": 33,
                                   "candidates": [{"token": 33, "score": 1.0}]})
        with self.assertRaisesRegex(ValueError, "off-path"):
            cr.validate_step(s)

    def test_rejects_wrong_context_and_score(self):
        s = step()
        s["positions"][0]["target"] = -1
        with self.assertRaisesRegex(ValueError, "accepted position"):
            cr.validate_step(s)
        s = step()
        s["positions"][0]["candidates"][0]["score"] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            cr.validate_step(s)

    def test_binary_query_and_target_log_join(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            def binary(filename, fmt, values):
                (directory / filename).write_bytes(struct.pack("<" + fmt * len(values), *values))
            binary("5-query-qwen.df_cand.bin", "i", [10, 11, 20, 21, 30, 31])
            binary("5-query-qwen.df_unary.bin", "f", [0., 1., 0., 1., 0., 1.])
            binary("5-query-qwen.dflash_tokens.bin", "i", [10, 20, 30])
            log = directory / "engine.log"
            log.write_text("INFO candidate-recall step=6 seq=3 depth=3 accepted=1 draft=10,20,30\n"
                           "INFO candidate-recall-pos step=6 seq=3 pos=1 draft=10 target=10\n"
                           "INFO candidate-recall-pos step=6 seq=3 pos=2 draft=20 target=21\n")
            assembled = cr.assemble(log, directory, 3, 2)
            self.assertEqual(len(assembled), 1)
            self.assertEqual(assembled[0]["query_step"], 5)
            self.assertEqual(assembled[0]["positions"][1]["candidates"][1]["token"], 21)
            cr.validate_step(assembled[0])
            log.write_text(log.read_text().replace("draft=10,20,30", "draft=10,20,33"))
            with self.assertRaisesRegex(ValueError, "no earlier matching"):
                cr.assemble(log, directory, 3, 2)

    def test_d3_and_d7_measured_and_break_even(self):
        with tempfile.TemporaryDirectory() as temp:
            p3, p7 = Path(temp) / "d3.jsonl", Path(temp) / "d7.jsonl"
            p3.write_text(json.dumps(step(3, 1)) + "\n")
            p7.write_text(json.dumps(step(7, 4)) + "\n")
            result = cr.analyse([p3, p7], {3: 10.0, 7: 12.0}, 10.0)
            by_name = {r["name"]: r for r in result["results"]}
            self.assertEqual(by_name["linear_d3"]["expected_accepted_per_step"], 1)
            self.assertEqual(by_name["linear_d3"]["extra_verify_break_even_ms"], 0)
            self.assertEqual(by_name["linear_d7"]["expected_accepted_per_step"], 4)
            self.assertEqual(by_name["linear_d7"]["extra_verify_break_even_ms"], 13.0)
            self.assertEqual(by_name["tree_3_from_d7"]["expected_accepted_per_step"], 3)
            self.assertEqual(by_name["tree_7_from_d3"]["expected_accepted_per_step"], 2)

    def test_missing_d7_is_not_filled_in(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "d3.jsonl"
            p.write_text(json.dumps(step(3, 1)) + "\n")
            r = cr.analyse([p], {3: 10.0}, 10.0)
            self.assertEqual(next(x for x in r["results"] if x["name"] == "linear_d7")
                             ["unavailable"], "no matched d-depth capture")

    def test_rejects_target_event_without_reached_row(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "engine.log"
            p.write_text("candidate-recall step=2 seq=3 depth=3 accepted=1 draft=10,20,30\n"
                         "candidate-recall-pos step=2 seq=3 pos=1 draft=10 target=10\n")
            with self.assertRaisesRegex(ValueError, "noncontiguous"):
                cr.read_target_log(p)


if __name__ == "__main__":
    unittest.main()
