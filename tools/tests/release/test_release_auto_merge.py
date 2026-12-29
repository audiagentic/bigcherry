from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bigcherry.release import release_auto_merge as auto


def pr(**changes):
    row = {"number": 7, "isCrossRepository": False, "labels": [], "autoMergeRequest": None, "headRefOid": "abc",
           "files": [{"path": path} for path in sorted(auto.FILES)]}
    return {**row, **changes}


class ReleaseAutoMergeTests(unittest.TestCase):
    def calls(self, row, marker=False):
        made = []

        def gh(*args):
            made.append(args)
            return json.dumps([row]) if args[1] == "list" else ""

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            if marker:
                (root / "releases").mkdir()
                (root / "releases" / "pin-transition-radiance.json").write_text("{}")
            auto.run(root, gh)
        return made[1:]

    def test_an_open_release_pr_is_queued_with_an_empty_body(self):
        self.assertEqual(self.calls(pr()),
                         [("pr", "merge", "7", "--auto", "--squash", "--body", "", "--match-head-commit", "abc")])

    def test_hold_label_marker_and_foreign_files_keep_it_open(self):
        held = [{"name": auto.HOLD}]
        for row, marker in ((pr(labels=held), False), (pr(), True), (pr(files=[{"path": "tools/x.py"}]), False)):
            self.assertEqual(self.calls(row, marker), [])
            queued = {**row, "autoMergeRequest": {"enabledAt": "now"}}
            self.assertEqual(self.calls(queued, marker), [("pr", "merge", "7", "--disable-auto")])

    def test_a_forks_branch_of_the_same_name_is_ignored(self):
        self.assertEqual(self.calls(pr(isCrossRepository=True)), [])

    def test_only_the_radiance_line_is_queued_and_after_the_branch_is_up_to_date(self):
        root = Path(__file__).resolve().parents[3]
        text = (root / ".github/workflows/release-please.yml").read_text(encoding="utf-8")
        self.assertGreater(text.index("release_auto_merge"), text.index("manifest_reconcile"))
        config = json.loads((root / "release-please-config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["packages"][auto.PACKAGE]["component"], auto.COMPONENT)


if __name__ == "__main__":
    unittest.main()
