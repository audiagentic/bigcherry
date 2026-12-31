"""Offline guards for concurrent pool pressure trials."""

import unittest

from pool_probe import OUTPUT, POOL, shares, verify


class SharedPool(unittest.TestCase):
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
