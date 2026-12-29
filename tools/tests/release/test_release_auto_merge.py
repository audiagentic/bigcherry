from __future__ import annotations

import json
import unittest
from pathlib import Path

from bigcherry.release import release_auto_merge as auto


def pr(**changes):
    row = {"number": 7, "isCrossRepository": False, "labels": [], "autoMergeRequest": None, "headRefOid": "abc",
           "files": [{"path": path} for path in sorted(auto.FILES)]}
    return {**row, **changes}


class ReleaseAutoMergeTests(unittest.TestCase):
    def calls(self, row, marker=False, later=None):
        made = []

        def gh(*args):
            made.append(args)
            if args[1] == "list":
                return json.dumps([row])
            if args[0] == "api":
                return auto.MARKER + "\n" if marker else "v2.13.0.json\n"
            return json.dumps(later or row) if args[1] == "view" else ""

        auto.run(gh)
        return [call for call in made if call[:2] == ("pr", "merge")]

    def test_an_open_release_pr_is_queued_with_an_empty_body(self):
        self.assertEqual(self.calls(pr()),
                         [("pr", "merge", "7", "--auto", "--squash", "--body", "", "--match-head-commit", "abc")])

    def test_hold_label_marker_and_foreign_or_no_files_keep_it_open(self):
        held = [{"name": auto.HOLD}]
        for row, marker in ((pr(labels=held), False), (pr(), True), (pr(files=[{"path": "tools/x.py"}]), False),
                            (pr(files=[]), False)):
            self.assertEqual(self.calls(row, marker), [])
            queued = {**row, "autoMergeRequest": {"enabledAt": "now"}}
            self.assertEqual(self.calls(queued, marker), [("pr", "merge", "7", "--disable-auto")])

    def test_a_hold_set_while_queueing_cancels_it(self):
        made = self.calls(pr(), later=pr(labels=[{"name": auto.HOLD}]))
        self.assertEqual(made[-1], ("pr", "merge", "7", "--disable-auto"))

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
