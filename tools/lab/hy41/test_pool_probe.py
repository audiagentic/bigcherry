"""Offline guards for concurrent pool pressure trials."""

import io
import json
import unittest
from unittest.mock import patch

import capacity
import growth
from pool_probe import OUTPUT, POOL, prefix, shares, verify


class SharedPool(unittest.TestCase):
    def test_distinct_cold_cycles(self):
        self.assertEqual(prefix(131072, 4, False, 2, 0), "Record 131072-4-0-2.\n")
        starts = {prefix(131072, 4, False, i, cycle) for i in range(4) for cycle in range(4)}
        self.assertEqual(len(starts), 16)

    def test_shared_budget(self):
        for clients in (4, 8):
            for uneven in (False, True):
                parts = shares(POOL, clients, uneven)
                self.assertEqual(len(parts), clients)
                self.assertEqual(sum(parts), POOL)
                self.assertEqual(len(set(parts)), 2 if uneven else 1)
        for total in (0, 4096, POOL + 16, POOL - 1):
            with self.assertRaises(ValueError):
                shares(total, 8, True)

    def test_reject_reuse_or_wrong_answer(self):
        usage = {"prompt_tokens": 8192 - OUTPUT, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 0}}
        result = {"answer": "LEMON-7120", "usage": usage}
        verify(result, result["answer"], 8192)
        with self.assertRaises(ValueError):
            verify(result, "LEMON-7121", 8192)
        usage["prompt_tokens_details"]["cached_tokens"] = 32
        with self.assertRaises(ValueError):
            verify(result, result["answer"], 8192)

    def test_exact_spelling_stays_required_in_both_trials(self):
        usage = {"prompt_tokens": 8192 - OUTPUT, "completion_tokens": 6, "prompt_tokens_details": {"cached_tokens": 0}}
        with self.assertRaises(ValueError):
            verify({"answer": "Lemon-7120", "usage": usage}, "LEMON-7120", 8192)
        for explicit in (False, True):
            with patch.object(capacity, "post", return_value=io.BytesIO(b'{"input_tokens":8192}')):
                body = capacity.prepare(8192, "LEMON-7120", 33, OUTPUT, port=1234, verbatim=explicit)
            text = body["messages"][0]["content"]
            self.assertIn("LEMON-7120", text)
            self.assertEqual("preserving uppercase" in text, explicit)
            if not explicit:
                self.assertTrue(text.endswith("What is the retrieval key? Return the key alone."))

    def test_external_helper_control_requires_explicit_rank_count(self):
        rank = dict.fromkeys((*growth.COUNTERS, "units_vram"), 0)
        data = {
            "kv_bytes_used": 3, "kv_bytes_carved": 4, "kv_tokens_used": 1, "steps": 1,
            "link": {"world": 1, "ranks": [rank]},
        }

        def stats(*args, **kwargs):
            return io.BytesIO(json.dumps(data).encode())

        with patch.object(growth, "urlopen", side_effect=stats):
            with self.assertRaisesRegex(ValueError, "expected 3"):
                growth.sample(18417, 0)
            self.assertEqual(growth.sample(18417, 0, expected_ranks=1)["ranks"], [rank])
            data["link"]["world"] = 3
            with self.assertRaisesRegex(ValueError, "expected 1"):
                growth.sample(18417, 0, expected_ranks=1)
