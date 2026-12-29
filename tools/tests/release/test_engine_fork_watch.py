"""RUM70 step 6: the fork watch's decisions, with stub hosts and a stub gh. No network."""

import json
import re
import sys
import tomllib
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from bigcherry.release import engine_fork_watch as watch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".github/scripts"))
import changed_paths  # noqa: E402

NOW = datetime(2026, 1, 10, tzinfo=UTC)


class Issues:
    """gh over one in-memory issue; records what was written."""

    def __init__(self, body=None):
        self.body, self.writes = body, []

    def __call__(self, *args):
        if args[:2] == ("issue", "list"):
            return json.dumps([] if self.body is None else [{"number": 7, "body": self.body}])
        self.writes.append(args[:2])
        if args[:2] == ("issue", "close"):
            self.body = None
        elif args[:2] in (("issue", "create"), ("issue", "edit")):
            self.body = args[args.index("--body") + 1]
        return ""


def pass_once(issues, pending, errors=(), age=timedelta(days=2)):
    state = watch.verdict(pending, list(errors), {tag: NOW - age for tag in pending}, NOW)
    return watch.update_issue(state, watch.body(pending, list(errors)), issues)


class Watch(unittest.TestCase):
    def test_current_writes_nothing(self):
        issues = Issues()
        self.assertEqual(pass_once(issues, []), "left")
        self.assertEqual(issues.writes, [])

    def test_young_pending_neither_opens_nor_closes(self):
        for issues in (Issues(), Issues("old text")):
            self.assertEqual(pass_once(issues, ["bc-radiance-1.0.0"], age=timedelta(hours=2)), "left")
            self.assertEqual(issues.writes, [])

    def test_late_opens_once_updates_on_change_and_closes_on_recovery(self):
        issues = Issues()
        self.assertEqual(pass_once(issues, ["bc-radiance-1.0.0"]), "opened")
        self.assertEqual(pass_once(issues, ["bc-radiance-1.0.0"]), "left")
        self.assertEqual(pass_once(issues, ["bc-radiance-1.0.0", "bc-radiance-1.1.0"]), "updated")
        self.assertIn("bc-radiance-1.1.0", issues.body)
        self.assertEqual(pass_once(issues, []), "closed")
        self.assertIsNone(issues.body)

    def test_error_is_late_at_once(self):
        issues = Issues()
        self.assertEqual(pass_once(issues, [], errors=["GITHUB: unreachable"]), "opened")
        self.assertIn("GITHUB: unreachable", issues.body)

    def status(self, *replies):
        replies, slept = list(replies), []
        result = watch.run_status(["status"], run=lambda *a, **k: replies.pop(0), sleep=slept.append)
        return result, len(slept), len(replies)

    def reply(self, code, errors=(), pending=()):
        text = json.dumps({"errors": list(errors), "pending": list(pending), "skipped": []})
        return SimpleNamespace(returncode=code, stdout=text + "\n", stderr="")

    def test_unreachable_is_tried_three_times(self):
        down = self.reply(1, errors=["GITHUB: unreachable"])
        self.assertEqual(self.status(down, self.reply(2, pending=["GITHUB: bc-radiance-1.0.0"])),
                         ((["bc-radiance-1.0.0"], []), 1, 0))
        self.assertEqual(self.status(down, down, down), (([], ["GITHUB: unreachable"]), 2, 0))

    def test_a_traceback_is_not_read_as_a_report(self):
        crash = SimpleNamespace(returncode=1, stdout="", stderr="Traceback\nKeyError: 'build'\n")
        (pending, errors), slept, _ = self.status(crash)
        self.assertEqual((pending, slept), ([], 0))
        self.assertIn("KeyError: 'build'", errors[0])

    def test_the_preview_job_sees_every_published_path(self):
        workflow = (ROOT / ".github/workflows/pr-ci.yml").read_text()
        block = re.search(r"- id: fork\n.*?<<'PATTERNS'\n(.*?)\n\s*PATTERNS\n", workflow, re.S).group(1)
        patterns = [line.strip() for line in block.splitlines() if not line.strip().startswith("#")]
        fork = tomllib.loads((ROOT / "engines/radiance/engine.toml").read_text())["fork"]
        for path in fork["own"]:
            changed = path if (ROOT / path).is_file() else path + "/new/file"
            self.assertIsNotNone(changed_paths.first_match([changed], patterns), path)


class BehindBody(unittest.TestCase):
    def test_a_default_branch_is_its_own_section_without_the_publisher_line(self):
        text = watch.body([], [], ["GITHUB: the default branch is main"])
        self.assertIn("Default branches to set:", text)
        self.assertNotIn("Errors:", text)
        self.assertNotIn("publisher pass", text)


if __name__ == "__main__":
    unittest.main()
