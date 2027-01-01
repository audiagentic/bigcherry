import inspect
from pathlib import Path
from unittest.mock import patch
import unittest

from decode_transfer import generate, interval, measure
from traffic import COUNTERS, delta


def sample(value):
    rank = dict.fromkeys(COUNTERS, value)
    return {"link": {"world": 3, "ranks": [
        dict(rank, units=512, units_vram=256 + i) for i in range(3)
    ]}}


class Traffic(unittest.TestCase):
    def test_per_rank_deltas(self):
        a, b = sample(8), sample(12)
        b["link"]["ranks"][1].update(routed_resident=9, units_vram=260)
        b["link"]["ranks"][2].update(routed=8, routed_resident=8)
        rows = delta(a, b)
        self.assertEqual([r["hit_pct"] for r in rows], [100, 25, ""])
        self.assertEqual(rows[1]["vram_end"], 260)
        self.assertEqual(rows[1]["stream_bytes"], 4)

    def test_invalid_pairs(self):
        for key, value in (("units", 511), ("ar_calls", 1), ("routed_resident", 20)):
            a, b = sample(2), sample(4)
            b["link"]["ranks"][2][key] = value
            with self.assertRaises(ValueError):
                delta(a, b)
        b["link"]["ranks"].pop()
        with self.assertRaises(ValueError):
            delta(a, b)

    def test_decode_interval(self):
        a = dict(sample(3), steps_prefill=2, steps_mixed=3, running=4, steps_decode=24)
        b = dict(a, **sample(9), steps_decode=65)
        steps, ranks = interval(a, b, 4)
        self.assertEqual(steps, 41)
        self.assertEqual(ranks[2]["h2d_bytes"], 6)
        for key, value in (("steps_prefill", 3), ("steps_mixed", 4), ("running", 3),
                           ("running", 5), ("steps_decode", 31)):
            with self.assertRaises(ValueError):
                interval(a, {**b, key: value}, 4)

    def test_decode_sampler_sends_generation_requests(self):
        # Bind the real client signature without opening a socket or waiting for a barrier.
        with patch("decode_transfer.ThreadPoolExecutor") as executor, patch("decode_transfer.Barrier"):
            submit = executor.return_value.__enter__.return_value.submit
            submit.return_value.result.side_effect = RuntimeError("offline")
            with self.assertRaisesRegex(RuntimeError, "offline"):
                measure(Path("unused"), 1, 4)
            self.assertEqual(submit.call_count, 4)
            for call in submit.call_args_list:
                func, *args = call.args
                self.assertIs(func, generate)
                bound = inspect.signature(func).bind(*args, **call.kwargs)
                self.assertIs(bound.arguments["prefill"], False)
