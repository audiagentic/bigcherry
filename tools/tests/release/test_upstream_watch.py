"""Real local Git; `gh` is a stand-in."""
import json
import tempfile
import unittest
from pathlib import Path

from bigcherry.release import upstream_watch as watch
from bigcherry.release.engine_fork import commit, git


class Issues:
    def __init__(self):
        self.rows, self.writes = [], []

    def __call__(self, *args):
        if args[:2] == ("issue", "list"):
            return json.dumps(self.rows)
        if args[:2] == ("issue", "create"):
            self.rows.append({"number": len(self.rows) + 1, "title": args[args.index("--title") + 1],
                              "body": args[args.index("--body") + 1], "state": "OPEN"})
        elif args[:2] == ("issue", "edit"):
            self.rows[int(args[2]) - 1]["body"] = args[args.index("--body") + 1]
        self.writes.append(args[:2])
        return ""


class NewRelease(unittest.TestCase):
    def test_the_highest_release_past_the_pin_and_no_pre_release(self):
        with tempfile.TemporaryDirectory() as temp:
            git(temp, "init", "-q", "--bare", "up")
            up = Path(temp) / "up"
            tree = git(up, "mktree", data=b"").decode().strip()
            made, parent = [], []
            for number in range(5):
                parent = [commit(up, tree, parent, str(1700000000 + number), str(number))]
                made += parent
            for name, at in (("v1.0.0", 0), ("v1.9.0", 1), ("v1.10.0", 2), ("v2.0.0-rc1", 3)):
                git(up, "tag", name, made[at])
            self.assertEqual(watch.newest_past_pin(up, made[0]), "v1.10.0")
            self.assertIsNone(watch.newest_past_pin(up, made[2]))


class OneIssue(unittest.TestCase):
    def test_one_issue_a_version_and_a_closed_one_stays_closed(self):
        gh = Issues()
        self.assertTrue(watch.wanted("v2.0.0", gh))
        self.assertEqual(watch.write_issue("v2.0.0", watch.body("v2.0.0", "abc", "clean", False), gh), "opened")
        self.assertFalse(watch.wanted("v2.0.0", gh))
        gh.rows[0]["state"] = "CLOSED"
        self.assertFalse(watch.wanted("v2.0.0", gh))
        self.assertEqual(watch.write_issue("v2.0.0", "again", gh), "left")
        self.assertEqual(len(gh.rows), 1)

    def test_a_failed_triage_is_reported_and_tried_again_in_the_same_issue(self):
        gh = Issues()
        watch.write_issue("v2.0.0", watch.body("v2.0.0", "abc", "boom", True), gh)
        self.assertTrue(watch.wanted("v2.0.0", gh))
        self.assertEqual(watch.write_issue("v2.0.0", watch.body("v2.0.0", "abc", "clean", False), gh), "updated")
        self.assertFalse(watch.wanted("v2.0.0", gh))
        self.assertEqual(len(gh.rows), 1)

    def test_no_line_of_the_report_can_end_the_block(self):
        text = watch.body("v2.0.0", "abc", "subject\n~~~~\n@someone", False)
        self.assertIn("\n~~~~~text\n", text)
        self.assertTrue(text.endswith("\n~~~~~\n"))

    def test_a_long_report_is_cut_below_githubs_limit(self):
        self.assertLess(len(watch.body("v2.0.0", "abc", "x" * 200000, False)), 65536)
        report = "diff: 1009 files\n" + "noise line\n" * 20000 + "verdict: composition-affected"
        text = watch.body("v2.0.0", "abc", report, False)
        self.assertLess(len(text), 65536)
        self.assertIn("diff: 1009 files\n", text)
        self.assertIn("\nverdict: composition-affected\n", text)
        self.assertIn("\n[cut: ", text)
