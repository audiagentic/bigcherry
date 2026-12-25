"""RUM74 step 3: every upstream policy the kv-cache component's origins.toml calls replaced starts, in rad0082, with a
return to our bc_ version, which the component defines; the watch in origins.toml is what reports upstream changes to
the bodies left unused."""
from __future__ import annotations

import re
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
COMPONENT = ROOT / "engines/radiance/components/kv-cache"
PATCH = ROOT / "engines/radiance/patches/rad0082_kv_cache_method/patch.py"


class Rad0082ReplacedPoliciesTests(unittest.TestCase):
    def test_each_replaced_function_returns_to_ours(self):
        patch = PATCH.read_text(encoding="utf-8")
        units = [u for u in tomllib.loads((COMPONENT / "origins.toml").read_text())["unit"]
                 if u["strategy"] == "replaced-function"]
        self.assertTrue(units)
        for unit in units:
            ours = (COMPONENT / unit["owned-source"]).read_text(encoding="utf-8")
            for name in unit["functions"]:
                cls, member = name.split("::")
                self.assertRegex(patch, rf"return bc_{member}\(", name)
                self.assertRegex(ours, rf"(?m)^\S.*\b{cls}::bc_{member}\(", name)
                self.assertIsNone(re.search(rf"(?m)^\S.*\b{cls}::{member}\(", ours), f"{name} is upstream's, not ours")


if __name__ == "__main__":
    unittest.main()
