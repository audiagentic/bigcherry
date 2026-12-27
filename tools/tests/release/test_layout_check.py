"""The card-free layout check (tools/bigcherry/release/layout_check.py) against a stand-in bc-serve."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from bigcherry.release import layout_check

# Stand-in: reads the layout like the real one does, then either refuses it or gets as far as card detection.
FAKE = f"""#!{sys.executable}
import sys
name, folder = sys.argv[2], sys.argv[sys.argv.index("--configs") + 1]
text = open(f"{{folder}}/{{name}}.yaml").read()
if "unknown-option" in text:
    print("bc-serve: explain: rejected the YAML: unknown-option is not a key", file=sys.stderr)
else:
    print("bc-serve: KFD topology missing: /empty/nodes", file=sys.stderr)
sys.exit(2)
"""


class LayoutCheck(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        serve = self.root / "release/radiance_home/bin/bc-serve"
        serve.parent.mkdir(parents=True)
        serve.write_text(FAKE)
        serve.chmod(0o755)
        self.layouts = self.root / "layouts"
        self.write("production/good", "cards: [0]\n")

    def write(self, name: str, text: str) -> None:
        path = self.layouts / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def run_check(self, version=None, production_only=False):
        return layout_check.check(self.root / "release", self.layouts, version, production_only)

    def test_a_layout_the_release_reads_passes(self):
        self.assertEqual(self.run_check(), ([], ["checked 1 layouts"]))

    def test_a_refused_layout_fails_with_the_reason(self):
        self.write("test/bad", "unknown-option: 1\n")
        failures, _ = self.run_check()
        self.assertEqual(len(failures), 1)
        self.assertIn("test/bad", failures[0])
        self.assertIn("is not a key", failures[0])
        self.assertEqual(self.run_check(production_only=True)[0], [])

    def test_a_newer_min_release_is_listed_for_a_test_layout_and_fails_a_production_one(self):
        newer = "unknown-option: 1\nx-bigcherry:\n  # why\n  description: d\n  min-release: 2131.0.0\n"
        self.write("test/newer", newer)
        failures, notes = self.run_check("2130.5.0")
        self.assertEqual(failures, [])
        self.assertIn("test/newer: needs release 2131.0.0", notes[0])
        self.write("production/newer", newer)
        self.assertEqual(len(self.run_check("2130.5.0")[0]), 1)
        # an equal release knows the key, so the layout is run (and the stand-in refuses it)
        self.assertEqual(len(self.run_check("2131.0.0")[0]), 2)

    def test_min_release_is_read_only_from_x_bigcherry(self):
        self.assertEqual(layout_check.min_release('x-bigcherry:\n  min-release: "1.2.3"\n'), "1.2.3")
        self.assertIsNone(layout_check.min_release("models:\n  min-release: 1.2.3\n"))
        self.assertIsNone(layout_check.min_release("x-bigcherry:\n  a: 1\nserver:\n  min-release: 1.2.3\n"))

    def test_a_named_heat_file_that_is_absent_fails(self):
        self.write("production/hot", 'x-bigcherry:\n  handoff: {heat: "@layouts/heat/a.heat"}  # @layouts/heat/comment\n')
        failures, _ = self.run_check()
        self.assertEqual(len(failures), 1)
        self.assertIn("production/hot: heat file a.heat is not in layouts/heat", failures[0])
        (self.layouts / "heat").mkdir()
        (self.layouts / "heat/a.heat").write_text("h")
        self.assertEqual(self.run_check()[0], [])

    def test_no_production_layout_is_an_error(self):
        (self.layouts / "production/good.yaml").unlink()
        with self.assertRaises(SystemExit):
            self.run_check()


if __name__ == "__main__":
    unittest.main()
