"""Offline accounting checks for the concurrent Hy4.1 workload."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import draft_report
import free_clients


class Clients(unittest.TestCase):
    def test_short_writing_burst_keeps_generation_metrics(self):
        def reply(body, *, port):
            self.assertEqual(body["max_tokens"], 8)
            return io.StringIO(json.dumps({
                "timings": {"ttft_ms": 212, "predicted_per_second": 33},
                "usage": {"prompt_tokens": 55, "completion_tokens": 8,
                          "prompt_tokens_details": {"cached_tokens": 0}},
                "choices": [{"message": {"content": "test"}}],
            }))

        with patch.object(free_clients, "post", side_effect=reply):
            row = free_clients.generate(18417, 4, 20, 0, Barrier(1), False, limit=8)
        self.assertEqual((row["output"], row["ttft"], row["rate"]), (8, 212, 33))

    def test_prompt_uses_input_tokens_and_short_answer(self):
        def reply(body, *, port):
            self.assertEqual(port, 18417)
            self.assertEqual(body["max_tokens"], 1)
            return io.StringIO(json.dumps({
                "timings": {"ttft_ms": 19, "prompt_per_second": 300},
                "usage": {"prompt_tokens": 110, "completion_tokens": 1,
                          "prompt_tokens_details": {"cached_tokens": 0}},
                "choices": [{"message": {"content": ""}}],
            }))

        with tempfile.TemporaryDirectory() as path, patch.object(free_clients, "post", reply), \
                patch.object(free_clients, "snapshot"), patch("time.monotonic", side_effect=[2, 4]):
            free_clients.sample(Path(path), 18417, 4, 0, True)
            result = json.loads((Path(path)/"batch4-0.json").read_text())
            self.assertEqual(result["total_tps"], 220)

    def test_cached_prompt_is_rejected(self):
        data = {"timings": {}, "usage": {"prompt_tokens_details": {"cached_tokens": 1}},
                "choices": [{"message": {"content": "Cloud"}}]}
        with patch.object(free_clients, "post", return_value=io.StringIO(json.dumps(data))), \
                self.assertRaises(ValueError):
            free_clients.generate(18417, 1, 0, 0, Barrier(1), True)

    def test_draft_report_pools_counters_and_checks_engine_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for i in range(3):
                path = folder / f"free1-{i}"
                path.with_suffix(".json").write_text(json.dumps({
                    "clients": 1, "trial": i, "wall": 2 + i,
                    "rows": [{"rate": 55, "accepted": 1, "proposed": i+1, "output": 128}],
                }))
                for suffix, n in ((".before", 12), (".after", 14+i)):
                    path.with_suffix(suffix).write_text(json.dumps({
                        "started_at": 9, "steps_decode": n, "step_ns_decode": n * 32_000_000,
                    }))
            self.assertEqual(draft_report.group(folder, 1)[3:], (42.67, 55, 6, 3, 50, 9, 32))
            for i in range(3):
                src, dst = folder / f"free1-{i}", folder / f"free1-{i+10}"
                for suffix in (".before", ".after"):
                    dst.with_suffix(suffix).write_bytes(src.with_suffix(suffix).read_bytes())
                sample = json.loads(src.with_suffix(".json").read_text())
                sample.update(trial=i+10, wall=2)
                dst.with_suffix(".json").write_text(json.dumps(sample))
            self.assertEqual(draft_report.group(folder, 1, first_single_trial=10)[3], 64)
            path.with_suffix(".after").write_text(json.dumps({
                "started_at": 10, "steps_decode": 24, "step_ns_decode": 800_000_000,
            }))
            with self.assertRaisesRegex(ValueError, "restart"):
                draft_report.group(folder, 1)

    def test_workload_counts_tokens_after_first_and_rejects_duplicate_trials(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            rows = []
            for task in ("writing", "math", "code", "copy"):
                for i in range(3):
                    rows.append(json.dumps(dict(task=task, trial=i, output=6, proposed=4,
                                                accepted=3, decode_tps=90 + i)))
                    for suffix, count in (("before", 2), ("after", 4)):
                        (folder / f"{task}-{i}.{suffix}").write_text(json.dumps({
                            "started_at": 1, "steps_decode": count, "step_ns_decode": count * 25_000_000,
                        }))
            raw = folder / "work.jsonl"
            raw.write_text("\n".join(rows))
            report = list(draft_report.workloads(folder))
            self.assertEqual(len(report), 4)
            self.assertEqual(report[0][1:], ("writing", 15, 12, 9, 75, 6, 2.5, 25, 91))
            rows[-1] = rows[0]
            raw.write_text("\n".join(rows))
            with self.assertRaisesRegex(ValueError, "distinct trials"):
                list(draft_report.workloads(folder))
