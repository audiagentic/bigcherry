"""The plan-neutral option list (native_plan_neutral.h) against the built engine's own option names.

Every native YAML option the engine knows but this list does not name is part of the stored-plan key; the list is the only
place that says an option is not. It must therefore stay a subset of the engine's options (a renamed or removed option leaves
a stale entry that silently keys nothing), unique, with a reason on each entry. Runs against the engine binary given by
BC_RADIANCE_BIN; BC_REQUIRE_BUILT=1 makes a missing binary a failure instead of a skip."""
import os
import re
import subprocess
import unittest
from pathlib import Path

from bigcherry.core import paths

HEADER = paths.REPO_ROOT / "engines" / "radiance" / "components" / "serving" / "native_plan_neutral.h"
BIN = os.environ.get("BC_RADIANCE_BIN", "")
REQUIRE = os.environ.get("BC_REQUIRE_BUILT") == "1"
ENTRY = re.compile(r'\{"(--[a-z0-9-]+)",\s*"([^"]+)"\}')


def entries():
    return ENTRY.findall(HEADER.read_text(encoding="utf-8"))


class PlanNeutralOptions(unittest.TestCase):
    def test_every_entry_is_unique_and_has_a_reason(self):
        flags = [f for f, _ in entries()]
        self.assertGreater(len(flags), 40)
        self.assertEqual(len(flags), len(set(flags)), "duplicate plan-neutral entry")
        self.assertTrue(all(r.strip() for _, r in entries()))

    def test_entries_are_options_of_the_built_engine(self):
        if not (BIN and Path(BIN).is_file()):
            self.assertFalse(REQUIRE, "BC_REQUIRE_BUILT is set but BC_RADIANCE_BIN is not a built engine")
            self.skipTest("no built engine (set BC_RADIANCE_BIN)")
        text = subprocess.run([BIN, "--help"], capture_output=True, text=True, check=False).stdout
        known = set(re.findall(r"^\s+([a-z0-9-]+): ", text, re.M)) | set(re.findall(r"^\s+--([a-z0-9-]+)", text, re.M))
        self.assertGreater(len(known), 150, "could not read the engine's option names from --help")
        stale = sorted(f for f, _ in entries() if f[2:] not in known)
        self.assertEqual(stale, [], f"plan-neutral entries the engine does not know: {stale}")


if __name__ == "__main__":
    unittest.main()
