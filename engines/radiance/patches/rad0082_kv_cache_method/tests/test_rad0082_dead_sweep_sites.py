"""RUM49. Both halves of the incremental sweep must unlink the removed subtree."""
from pathlib import Path
import unittest

from bigcherry.release.pin_triage import function_text

PREFIX = Path(__file__).resolve().parents[3] / "components/kv-cache/engine/prefix.cpp"


class Rad0082DeadSweepSitesTests(unittest.TestCase):
    def test_both_sweep_phases_preserve_closure(self):
        sweep, = function_text(PREFIX.read_text(), "PrefixCache::sweep_dead_budget")
        self.assertEqual(sweep.count("remove_subtree("), 2)
        self.assertNotIn("map_.erase(", sweep)
        self.assertNotIn("lru_.erase(", sweep)
