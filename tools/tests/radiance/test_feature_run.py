"""One answer per kind, from small fixture logs and counters."""
import tempfile
import unittest
from pathlib import Path

from bigcherry.analysis import feature_run

LOG = ("I req a done from 127.0.0.1:1 finish=stop prompt=900 (cache 512) gen=4\n"
       "I mover: 601 dispatches, 0 promotions, 0 demotions, 0 staged\n")
METRICS = ('# TYPE radiance:draft_tokens_total counter\nradiance:draft_tokens_total{model="m"} 40\n'
           'radiance:draft_tokens_total{model="n"} 2\nradiance:engine_steps_mixed_total 0\n')


class FeatureRunTests(unittest.TestCase):
    def test_saved_readiness_is_not_activity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "engine-3.log").write_text(LOG + "native prequeue on\n")
            (root / "effective.v1.json").write_text(
                '{"version":1,"features":{"helper_prequeue":{"state":"does not apply"},'
                '"kv_host_tier":{"state":"on"},"expert_workers":{"state":"off"},'
                '"speculation":{"state":"not acting","reason":"SECRET"}}}')
            rows = feature_run.answers_for_run(root)
            self.assertEqual(rows["helper_prequeue"]["answer"], "does_not_apply")
            self.assertEqual(rows["kv_host_tier"]["answer"], "unknown")
            self.assertEqual(rows["expert_workers"]["answer"], "off")
            self.assertEqual(rows["speculation"]["answer"], "ignored")
            self.assertNotIn("SECRET", str(rows))
            (root / "metrics.prom").write_text(METRICS)
            self.assertEqual(feature_run.answers_for_run(root)["speculation"]["answer"], "acted")
            (root / "effective.v1.json").write_text("{")
            self.assertEqual(feature_run.answers_for_run(root), feature_run.answers(*feature_run.read_run(root)))

    def test_answers(self):
        config = {"tp": 1, "num-speculative-tokens": 0, "x": {}}
        rows = feature_run.answers(LOG, feature_run.read_counters(METRICS), config)
        self.assertEqual(rows["prefix_cache"]["answer"], "acted")
        self.assertEqual(rows["speculation"], {"answer": "acted", "reason": "count 42"})  # the run outranks the config
        self.assertEqual(rows["mixed_prefill"]["answer"], "idle")
        self.assertEqual(rows["live_policy"]["answer"], "does_not_apply")
        self.assertEqual(rows["tensor_parallel"]["answer"], "does_not_apply")
        self.assertEqual(rows["kv_host_tier"]["answer"], "unknown")

    def test_without_saved_counters_nothing_counter_based_is_claimed(self):
        rows = feature_run.answers("", None, {"num-speculative-tokens": 0, "x": {}})
        self.assertEqual(rows["mixed_prefill"]["answer"], "unknown")
        self.assertEqual(rows["speculation"]["answer"], "off")

    def test_helper_lines(self):
        config = {"tp": 1, "x": {"helpers": [{}], "handoff": {}}}
        done = "I req a done from 127.0.0.1:1 finish=stop prompt=9 gen=4\n"
        ready = ("r3_moe_worker: native prequeue lane 0 rows 4 entries 2048 epoch 1\n"
                 "r3_moe_worker: native prequeue on\nr3_moe_worker: combine steps 0, CPU 0.0 ms\n")
        on = feature_run.answers(done + ready, None, config)
        self.assertEqual(on["helper_prequeue"]["answer"], "acted")
        self.assertEqual(on["helper_combine"]["answer"], "idle")
        self.assertEqual(on["live_moves"]["answer"], "unknown")
        self.assertEqual(feature_run.answers(ready, None, config)["helper_prequeue"]["answer"], "idle")
        refused = feature_run.answers(done + "native prequeue lane 0 rows 4 entries 2048 epoch 1\n"
                                      "r3_moe_worker: native prequeue refused on a qualifying helper\n", None, config)
        self.assertEqual(refused["helper_prequeue"]["answer"], "ignored")
        ruled_out = feature_run.answers(done + "native prequeue not used (needs no placement policy)\n", None, config)
        self.assertEqual(ruled_out["helper_prequeue"]["answer"], "ignored")
        self.assertEqual([r["feature_id"] for r in feature_run.records(refused, "m", "r")].count("helper_prequeue"), 1)
        self.assertNotIn("helper_prequeue", [r["feature_id"] for r in feature_run.records(ruled_out, "m", "r")])

    def test_one_lane_refused_and_one_on_counts_as_acted(self):
        config = {"tp": 1, "x": {"helpers": [{}], "handoff": {}}}
        log = ("I req a done from 127.0.0.1:1 finish=stop prompt=9 gen=4\n"
               "r3_moe_worker: native prequeue not used on lane 0: weight table claim; it takes the stock path\n"
               "weight table claim refused: a table that is not settled\nr3_moe_worker: native prequeue on\n")
        self.assertEqual(feature_run.answers(log, None, config)["helper_prequeue"]["answer"], "acted")

    def test_helpers_of_an_earlier_start_are_left_out(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, text in (("engine-1-10.log", "old\n"), ("helper0-1-10.log", "old helper\n"),
                               ("engine-2-20.log", "new\n"), ("helper0-2-20.log", "new helper\n")):
                (Path(folder) / name).write_text(text)
            self.assertEqual(feature_run.read_run(Path(folder))[0], "new\nnew helper\n")

    def test_records_and_run_folder(self):
        rows = {"a": {"answer": "acted", "reason": "count 1"}, "b": {"answer": "unknown", "reason": "x"}}
        self.assertEqual(feature_run.records(rows, "m", "r1"),
                         [{"feature_id": "a", "model": "m", "release": "r1", "answer": "acted", "reason": "count 1"}])
        with tempfile.TemporaryDirectory() as folder:
            self.assertRaises(ValueError, feature_run.read_run, Path(folder))
            (Path(folder) / "engine-measuring-1.log").write_text("no")
            (Path(folder) / "engine-1.log").write_text(LOG)
            self.assertEqual(feature_run.read_run(Path(folder)), (LOG, None))


if __name__ == "__main__":
    unittest.main()
