import io
import unittest
import urllib.error
from unittest.mock import patch as mock

from bigcherry.release import engine_fork_default as default

FORK = "https://git.stilldeadco.de/me/fork"


class Default(unittest.TestCase):
    def test_the_newest_bc_branch_by_version_not_by_name(self):
        listing = ("ref: refs/heads/main\tHEAD\nabc\tHEAD\nabc\trefs/heads/main\n"
                   "abc\trefs/heads/bc/v2.9.1\nabc\trefs/heads/bc/v2.13.0\n")
        with mock.object(default.subprocess, "check_output", return_value=listing):
            self.assertEqual(default.read(FORK), ("main", "bc/v2.13.0"))

    def test_set_once_and_read_back(self):
        state, sent = ["main"], []

        def write(url, token, body):
            sent.append((url, body))
            state[0] = body["default_branch"]

        read = lambda _: (state[0], "bc/v2.13.0")
        self.assertFalse(default.set_default("FORGE", FORK, "t", dry_run=True, read=read, patch=write)["changed"])
        self.assertEqual(sent, [])
        self.assertTrue(default.set_default("FORGE", FORK, "t", dry_run=False, read=read, patch=write)["changed"])
        self.assertFalse(default.set_default("FORGE", FORK, "t", dry_run=False, read=read, patch=write)["changed"])
        self.assertEqual(sent, [("https://git.stilldeadco.de/api/v1/repos/me/fork", {"default_branch": "bc/v2.13.0"})])

    def test_a_refusal_is_a_warning_that_names_the_right(self):
        def refuse(url, token, body):
            raise urllib.error.HTTPError(url, 403, "no", {}, io.BytesIO(b"required scope"))

        result = default.set_default("FORGE", FORK, "t", dry_run=False, read=lambda _: ("main", "bc/v2.13.0"), patch=refuse)
        self.assertIn("403 required scope", result["warning"])
        self.assertIn("write:repository", result["warning"])

    def test_the_mirror_is_set_through_githubs_api_and_a_missing_token_warns(self):
        sent, state = [], ["main"]

        def write(url, token, body):
            sent.append(url)
            state[0] = body["default_branch"]

        read = lambda _: (state[0], "bc/v2.13.0")
        mirror = "https://github.com/me/fork.git"
        missing = default.set_default("GITHUB", mirror, "", dry_run=False, read=read, patch=write)
        self.assertIn("RADIANCE_GITHUB_ADMIN_TOKEN", missing["warning"])
        self.assertEqual(sent, [])
        self.assertTrue(default.set_default("GITHUB", mirror, "t", dry_run=False, read=read, patch=write)["changed"])
        self.assertEqual(sent, ["https://api.github.com/repos/me/fork"])

    def test_one_unreachable_host_does_not_skip_the_other(self):
        tried = []

        def one(host, address, token, *, dry_run):
            tried.append(host)
            if host == "FORGE":
                raise urllib.error.URLError("down")
            return {"default": "bc/v2.13.0", "changed": False}

        with mock.dict(default.os.environ, {"BC_FORK_FORGE": "a", "BC_FORK_GITHUB": "b"}), \
                mock.object(default, "set_default", one), mock("sys.stdout", new_callable=io.StringIO) as out:
            self.assertEqual(default.run(type("Args", (), {"dry_run": True})), 0)
        self.assertEqual(tried, ["FORGE", "GITHUB"])
        self.assertIn("::warning::FORGE: the default branch was not set (URLError)", out.getvalue())

    def test_the_about_text_is_written_only_when_it_differs(self):
        sent = []
        write = lambda url, token, body: sent.append((url, body))
        mirror = "https://github.com/me/fork.git"
        same = default.set_about("GITHUB", mirror, "t", "words", dry_run=False, described=lambda _: "words", patch=write)
        self.assertEqual((same, sent), ({"changed": False}, []))
        old = lambda _: "old"
        self.assertEqual(default.set_about("GITHUB", mirror, "t", "words", dry_run=True, described=old, patch=write)
                         ["would set"], "words")
        self.assertIn("warning", default.set_about("GITHUB", mirror, "", "words", dry_run=False, described=old, patch=write))
        self.assertEqual(sent, [])
        self.assertTrue(default.set_about("GITHUB", mirror, "t", "words", dry_run=False, described=old, patch=write)["changed"])
        self.assertEqual(sent, [("https://api.github.com/repos/me/fork", {"description": "words"})])
        found = default.problems({"GITHUB": mirror}, read=lambda _: ("bc/v1.0.0", "bc/v1.0.0"), about="words", described=old)
        self.assertIn("the About text differs", found[0])

    def test_the_watch_lists_each_host_that_is_behind(self):
        read = lambda address: ("main" if address == "a" else "bc/v2.13.0", "bc/v2.13.0")
        found = default.problems({"GITHUB": "a", "FORGE": "b"}, read=read)
        self.assertEqual(len(found), 1)
        self.assertIn("GITHUB: the default branch is main", found[0])
