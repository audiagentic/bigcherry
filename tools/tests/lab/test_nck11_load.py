import importlib.util
import json
import unittest
from pathlib import Path

path = Path(__file__).resolve().parents[2] / "lab/radiance/nck11_load.py"
spec = importlib.util.spec_from_file_location("load", path)
load = importlib.util.module_from_spec(spec)
spec.loader.exec_module(load)


class Sessions(unittest.TestCase):
    def setUp(self):
        self.before = dict.fromkeys(load.METRICS, 0)
        self.before[load.LIMIT] = 300000
        self.after = self.before.copy()
        self.peak = {**self.before, load.RUN: 2, "decoding": 2}
        self.sizes = [32768, 262144]
        self.records = [
            {
                "sent": 0,
                "first": 1 + i,
                "last": 5 + i,
                "finished": 6 + i,
                "usage": {
                    "prompt_tokens": n - 256,
                    "completion_tokens": 256,
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
                "sha256": str(i),
            }
            for i, n in enumerate(self.sizes)
        ]

    def summary(self):
        return load.summarize(
            self.sizes, 256, self.records, self.before, self.peak, self.after
        )

    def test_undersized_pool(self):
        import tempfile
        from unittest.mock import patch

        self.before[load.LIMIT] = sum(self.sizes) - 1
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(load, "sample", return_value=self.before),
            patch.object(load, "client") as client,
        ):
            path = Path(tmp) / "load.jsonl"
            self.assertFalse(load.run("url", self.sizes, 512, 0, path))
            client.assert_not_called()
            record = json.loads(path.read_text())
            self.assertEqual(record["result"]["qualified_sessions"], 0)
            self.assertEqual(record["before"][load.LIMIT], sum(self.sizes) - 1)

    def test_mixed(self):
        s = self.summary()
        self.assertEqual(s["qualified_sessions"], 2)
        self.assertEqual(s["p95_first_s"], 2)
        self.assertEqual(s["overlap_s"], 3)
        self.assertAlmostEqual(s["wall_tps"], 512 / 7)

    def test_queue_or_duplicate(self):
        self.records[1]["first"] = 5.5
        self.assertEqual(self.summary()["qualified_sessions"], 0)
        self.records[1]["first"] = 2
        self.records[1]["sha256"] = "0"
        self.assertEqual(self.summary()["qualified_sessions"], 0)

    def test_residency(self):
        for key in load.FAULTS:
            with self.subTest(key=key):
                self.after[key] = 1
                self.assertEqual(self.summary()["qualified_sessions"], 0)
                self.after[key] = 0
        self.peak[load.RUN] = 1
        self.assertEqual(self.summary()["qualified_sessions"], 0)
        self.peak[load.RUN] = 2
        self.before[load.LIMIT] = 1000
        self.assertEqual(self.summary()["qualified_sessions"], 0)

    def test_incomplete(self):
        self.records[0]["usage"]["completion_tokens"] = 1
        self.assertEqual(self.summary()["qualified_sessions"], 0)
        self.records[0]["usage"]["completion_tokens"] = 256
        self.records[0]["usage"]["prompt_tokens_details"]["cached_tokens"] = 1
        self.assertEqual(self.summary()["qualified_sessions"], 0)

    def test_itl(self):
        samples = [
            load.parse_metrics(
                "\n".join(
                    [f"{k}{{}} 0" for k in load.METRICS]
                    + [
                        f'{load.ITL}{{le="{le}"}} {v}'
                        for le, v in zip(("0.01", "0.05", "+Inf"), values, strict=True)
                    ]
                )
            )
            for values in ([0, 5, 10], [10, 24, 30])
        ]
        self.assertEqual(load.itl_upper_bound(*samples, 0.5), 0.01)
        self.assertEqual(load.itl_upper_bound(*samples, 0.95), 0.05)
        self.assertIsNone(load.itl_upper_bound(*samples, 1))

    def test_events(self):
        lines = [b'data: {"choices":[{"text":"xyz"}]}\n'] * 2 + [
            b'data: {"usage":{"completion_tokens":2},"choices":[]}\n',
            b"data: [DONE]\n",
        ]
        record = load.read_stream(lines, iter([7, 9]).__next__)
        self.assertEqual(record["max_gap_s"], 2)
        with self.assertRaises(RuntimeError):
            load.read_stream(lines[:-1])
        with self.assertRaises(RuntimeError):
            load.read_stream([b'data: {"error":"test"}'])

    def test_distinct_prefix(self):
        a, b = [json.loads(load.payload(32768, 512, i))["prompt"] for i in (0, 1)]
        self.assertNotEqual(a[0], b[0])
        self.assertEqual(len(a), 32768 - 512)

    def test_missing_and_multiple_series(self):
        rows = [f'{name}{{model_name="nemochonk"}} 1' for name in load.METRICS]
        self.assertEqual(load.parse_metrics("\n".join(rows))[load.RUN], 1)
        for bad in [rows[:-1], rows + rows[:1]]:
            with self.assertRaises(ValueError):
                load.parse_metrics("\n".join(bad))

    def test_reuse_is_separate(self):
        prefix = [32000] * 2048
        a, b = [
            json.loads(load.payload(32768, 512, i, prefix))["prompt"] for i in (0, 1)
        ]
        self.assertEqual(a[:2048], prefix)
        self.assertNotEqual(a[2048], b[2048])
        self.assertEqual(len(a), 32768 - 512)
        for cached, expected in ((0, 0), (1024, 2), (2048, 2), (2049, 0)):
            for reply in self.records:
                reply["usage"]["prompt_tokens_details"]["cached_tokens"] = cached
            result = load.summarize(
                self.sizes,
                256,
                self.records,
                self.before,
                self.peak,
                self.after,
                len(prefix),
            )
            self.assertEqual(result["qualified_sessions"], expected)
            self.assertEqual(self.summary()["qualified_sessions"], 0 if cached else 2)

    def test_abort_and_resume(self):
        import io
        from unittest.mock import patch

        for cached in (0, 2048):
            log = io.StringIO()
            streamed = io.BytesIO(b'data: {"choices":[{"text":"one"}]}\n')
            usage = {
                "prompt_tokens": 2048,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": cached},
            }
            resumed = io.BytesIO(json.dumps({"usage": usage}).encode())
            with (
                patch.object(load, "sample", return_value=self.before),
                patch.object(load, "aborts", side_effect=[2, 3]),
                patch.object(
                    load.urllib.request, "urlopen", side_effect=[streamed, resumed]
                ),
            ):
                if cached:
                    load.cancel_and_resume("http://localhost", [32000] * 2048, log)
                else:
                    with self.assertRaisesRegex(RuntimeError, "resume unconfirmed"):
                        load.cancel_and_resume("http://localhost", [32000] * 2048, log)
            self.assertTrue(streamed.closed)
            self.assertEqual(
                json.loads(log.getvalue().splitlines()[1])["resume"], usage
            )
