"""RSC57: a large lane's loop makes no plain HIP runtime copy or fill while other lanes are armed."""

import re
import unittest
from pathlib import Path

HEADER = Path(__file__).resolve().parents[3] / "engines/radiance/components/moe-remote/moe_remote_gpu.h"
PLAIN = re.compile(r"\bhipMem(?:cpy|set)\(")


def body(source: str, signature: str) -> str:
    start = source.index(signature)
    depth, at = 0, source.index("{", start)
    for i in range(at, len(source)):
        depth += {"{": 1, "}": -1}.get(source[i], 0)
        if not depth:
            return source[at : i + 1]
    raise AssertionError(f"no end of {signature}")


class LargeLaneCopies(unittest.TestCase):
    def test_no_plain_copy_in_what_the_large_loop_calls(self):
        source = HEADER.read_text(encoding="utf-8")
        for signature in ("int enqueue_native(", "bool collect_lane_timing(", "bool sync_lane(",
                          "hipError_t query_lane(", "bool lane_stats("):
            with self.subTest(signature):
                self.assertIsNone(PLAIN.search(body(source, signature)))
        self.assertIsNotNone(PLAIN.search("if (hipMemcpy(a, b, n, k) == hipSuccess)"))


if __name__ == "__main__":
    unittest.main()
