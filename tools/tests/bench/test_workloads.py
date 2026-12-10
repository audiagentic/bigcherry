"""Card-free tests: corpus/prompt identity, metadata parsing, append and comparisons."""
from __future__ import annotations

import json
import statistics
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bigcherry.bench import workloads as w


class WorkloadsTest(unittest.TestCase):
    def test_catalog_and_canonical_ids(self):
        entries = w.catalog()
        self.assertEqual(set(entries), {
            "prefill-doc-44k", "cold-27k-ttft", "cold-8k-ttft", "decode-1stream", "decode-multiprompt-1stream",
            "decode-4stream", "decode-6stream", "pwr-phases", "reuse-below-pressure", "reuse-pressure", "reuse-pressure-72",
        })
        self.assertTrue(all(v["version"] == (2 if k == "reuse-pressure" else 1) for k, v in entries.items()))

    def test_board_watts_only_when_asked(self):
        cfg = {"kind": "stream"}
        readings = iter([{"0000:03:00.0": 200.0, "0000:09:00.0": 150.0}] * 1000)

        def slow_run(*_):
            import time
            time.sleep(0.1)
            return {"decode_tps": {"median": 30.0, "unit": "tok/s"}}, {}
        with patch.object(w, "_run_kind", side_effect=slow_run), \
                patch.object(w.host_facts, "board_watts", side_effect=lambda: next(readings)):
            metrics, detail = w.execute("decode-1stream", "http://example", Path("."), cfg, 0.01)
        watts = metrics["run_board_watts"]
        self.assertEqual(watts["median"], {"0000:03:00.0": 200.0, "0000:09:00.0": 150.0})
        self.assertEqual(watts["total_median"], 350.0)
        self.assertGreater(len(watts["per_rep"]), 2)
        self.assertEqual(detail["power_sample_seconds"], 0.01)
        self.assertIsNone(w._metric_phase("run_board_watts"), "structured: kept in the record, not a phase metric")
        with patch.object(w, "_run_kind", side_effect=slow_run):
            self.assertNotIn("run_board_watts", w.execute("decode-1stream", "http://example", Path("."), cfg)[0])

    def test_doc_slices_retain_original_offset_and_prompt(self):
        blob = "some-very-long-doc-body-" * 20000
        rows = list(w.doc_slices(blob, 44000, 1, 3))
        self.assertEqual(len(rows), 3)
        for k, prompt in rows:
            offset = (k * 7919 * 44000) % max(1, len(blob) - int(44000 * 3.9))
            self.assertEqual(prompt, f"[doc 44000 {k}] " + blob[offset:offset + int(44000 * 3.9)])

    def test_doc_record_exact_usage_median_and_corpus_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            docs = Path(tmp) / "docs"
            docs.mkdir()
            (docs / "one.md").write_text("paragraph " * 10000)
            cfg = {"target_tokens": 44000, "reps": 3, "max_tokens": 1, "chars_per_token": 3.9}
            with patch.object(w, "request", side_effect=[
                (10, {"usage": {"prompt_tokens": 46000, "completion_tokens": 1}}),
                (20, {"usage": {"prompt_tokens": 44000, "completion_tokens": 1}}),
                (10, {"usage": {"prompt_tokens": 49000, "completion_tokens": 1}}),
            ]):
                metrics, detail = w._run_doc(cfg, "http://example", Path(tmp))
            self.assertEqual(metrics["prefill_tps"]["median"], 4600)
            self.assertEqual([r["slice"] for r in metrics["prefill_tps"]["per_rep"]], [1, 2, 3])
            self.assertEqual(len(detail["corpus_sha256"]), 64)

    def test_readonly_power_state_per_bdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drm = root / "class/drm"
            drm.mkdir(parents=True)
            dev = root / "devices/pci0000:00/0000:03:00.0"
            (dev / "hwmon/hwmon3").mkdir(parents=True)
            (drm / "card0").mkdir()
            (drm / "card0/device").symlink_to(dev, target_is_directory=True)
            (dev / "hwmon/hwmon3/power1_cap").write_text("272000000\n")
            (dev / "power_dpm_force_performance_level").write_text("auto\n")
            (dev / "pp_od_clk_voltage").write_text(
                "OD_SCLK:\n0: 500MHz\n1: 3040MHz\nOD_MCLK:\n0: 97Mhz\n1: 1250MHz\nOD_VDDGFX_OFFSET:\n-125mV\n"
            )
            self.assertEqual(w.host_facts.power_state(root)["0000:03:00.0"], {
                "power1_cap_uw": 272000000, "vddgfx_offset_mv": -125,
                "od_sclk_max_mhz": 3040, "od_mclk_max_mhz": 1250, "perf_level": "auto",
            })

    def test_exact_manifest_options_and_unknown_without_proof(self):
        self.assertEqual(w.manifest_info(None)["policy"]["state"], "unknown")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "radiance_home").mkdir()
            (root / "bigcherry-build-metadata-radiance.json").write_text(
                json.dumps({"source_commit": "abc", "build_id": "b123"})
            )
            m = {
                "metadata": {"content_digest": "sha256:001"},
                "spec": {
                    "processes": {"engine": {
                        "runtime": {"radiance_home": str(root / "radiance_home")},
                        "execution": {"num_speculative_tokens": 3, "kv_cache_dtype": "fp8"},
                        "scheduler": {"max_num_batched_tokens": 2048},
                    }},
                    "resources": {"host": {"pool_mib": 9216, "kv_mib": 12288}},
                    "handoff": {"placement": {"live_policy": {}}},
                    "intent": {"layout": "flashnext-4gpu", "model": "model"},
                },
            }
            path = root / "manifest.json"
            path.write_text(json.dumps(m))
            row = w.manifest_info(path)
            self.assertEqual(row["build_commit"], "abc")
            self.assertEqual(row["policy"]["state"], "on")
            self.assertEqual(row["layout"], "flashnext-4gpu")
            self.assertEqual(row["options"]["spec_depth"], 3)
            self.assertEqual(row["options"]["host_pool_mib"], 9216)

    def test_http_missing_usage_does_not_invent_tokens(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

            def read(self):
                return b'{"usage":{},"choices":[{"text":"x"}]}'

        with patch.object(w.urllib.request, "urlopen", return_value=FakeResponse()), patch.object(w, "served_model", return_value="m"), \
                self.assertRaisesRegex(w.WorkloadError, "exact usage"):
            w.request("http://host", "hello", 1)

    def test_multiprompt_reports_per_prompt_counters_and_median_ms_per_step(self):
        cfg = w.catalog()["decode-multiprompt-1stream"]
        ms = {s: 13.0 + (i % 3) for i, s in enumerate(cfg["seeds"])}   # a step cost; tokens/step moves with the prompt

        def fake_run(url, model, counts, target, max_tokens, reps, **kw):
            seed = kw["seed"]
            engine = {"decode_ms_per_step": ms[seed], "decode_tokens_per_step": 2.0 + seed / 100,
                      "decode_tps_engine": 150.0 + seed, "draft_acceptance": 0.5, "engine_steps_decode_total": 190.0}
            return {"ok": True, "rounds": [{"engine": engine, "per_stream": [{"prompt_tokens": 450}]}]}

        with patch.object(w.stream_bench, "run", side_effect=fake_run) as run, patch.object(w, "served_model", return_value="m"):
            metrics, detail = w._run_kind(cfg, "http://h", Path("."), {})
        self.assertEqual(run.call_count, len(cfg["seeds"]))
        self.assertEqual(metrics["decode_ms_per_step"]["median"], statistics.median(ms.values()))
        self.assertEqual([p["seed"] for p in metrics["decode_ms_per_step"]["per_rep"]], cfg["seeds"])
        self.assertEqual(metrics["decode_ms_per_step"]["unit"], "ms")
        self.assertIn("decode_tokens_per_step", metrics)
        self.assertEqual(detail["completed_prompts"], len(cfg["seeds"]))
        self.assertTrue(all(w._metric_phase(k) == "decode" for k in metrics))

    def test_multiprompt_refuses_a_prompt_without_engine_counters(self):
        cfg = w.catalog()["decode-multiprompt-1stream"]
        rec = {"ok": True, "rounds": [{"engine": {"decode_tps_engine": 1.0}, "per_stream": [{"prompt_tokens": 450}]}]}
        with patch.object(w.stream_bench, "run", return_value=rec), patch.object(w, "served_model", return_value="m"), \
                self.assertRaisesRegex(w.WorkloadError, "decode_ms_per_step"):
            w._run_kind(cfg, "http://h", Path("."), {})


if __name__ == "__main__":
    unittest.main()
