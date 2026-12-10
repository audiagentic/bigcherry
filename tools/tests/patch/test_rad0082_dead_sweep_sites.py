"""RUM49: the dead sweep has two identical removal sites; both must go through the subtree removal (which unlinks the
entry from its parent's child list). A plain `replace` matching two sites rewrites only the first and leaves the second
erasing an entry the parent still lists, which the next descendant walk dereferences."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

PATCH = Path(__file__).resolve().parents[3] / "engines/radiance/patches/rad0082_kv_cache_method/patch.py"


class Rad0082DeadSweepSitesTests(unittest.TestCase):
    def test_both_sites_are_rewritten(self):
        text = PATCH.read_text(encoding="utf-8")
        start = text.index("Edit(id='kv-cache-prefix-cpp-6'")
        edit = text[start:text.index("rationale=", start)]
        self.assertIn("expect_matches=2", edit)
        self.assertRegex(edit, r"mode='replace_all'")
        self.assertIsNone(re.search(r"mode='replace'[,)]", edit))


if __name__ == "__main__":
    unittest.main()
