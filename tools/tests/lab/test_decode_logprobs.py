import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lab" / "radiance"))
import decode_logprobs


class ByTextTests(unittest.TestCase):
    def test_two_ids_with_one_text_add_their_probabilities(self):
        # The measured case: the chosen " " at -0.17, and a second " " far down the list that used to replace it.
        top = decode_logprobs.by_text([{"token": " ", "logprob": -0.1707}, {"token": " $", "logprob": -1.8522},
                                       {"token": " ", "logprob": -15.17}])
        self.assertEqual(sorted(top), [" ", " $"])
        self.assertAlmostEqual(math.exp(top[" "]), math.exp(-0.1707) + math.exp(-15.17), places=12)
        self.assertEqual(top[" $"], -1.8522)

    def test_order_does_not_matter(self):
        entries = [{"token": "a", "logprob": -3.0}, {"token": "a", "logprob": -1.0}]
        self.assertEqual(decode_logprobs.by_text(entries), decode_logprobs.by_text(entries[::-1]))


if __name__ == "__main__":
    unittest.main()
