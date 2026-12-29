"""The forks' version branch follows main (RUM81). Local bare repositories only."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bigcherry.release import engine_fork as fork
from bigcherry.release import engine_fork_follow as follow
from bigcherry.release import engine_fork_sync as sync


class Follow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        terms = patch.object(fork.forbidden_terms, "configured_terms", return_value=["forbiddenword"])
        terms.start()
        self.addCleanup(terms.stop)
        self.root = self.tmp / "tool"
        self.root.mkdir()
        fork.git(str(self.root), "init", "-q")
        self.hosts = {}
        for name in ("FORGE", "GITHUB"):
            path = self.tmp / name
            path.mkdir()
            fork.git(str(path), "init", "-q", "--bare")
            self.hosts[name] = str(path)
        self.base = None

    def main_commit(self, text):
        (self.root / "f").write_text(text)
        fork.git(str(self.root), "add", "f")
        tree = fork.oid(str(self.root), "write-tree")
        parents = [self.base] if self.base else []
        self.base = fork.commit(str(self.root), tree, parents, "1700000000", text)
        return self.base

    def generated(self, text):
        """What `generate` leaves: the patched engine, and on it the tagged tree of the fork."""
        repo = self.tmp / f"gen-{len(list(self.tmp.iterdir()))}"
        repo.mkdir()
        fork.git(str(repo), "init", "-q")

        def snapshot(files, parents):
            for name, body in files.items():
                (repo / name).write_text(body)
                fork.git(str(repo), "add", name)
            return fork.commit(str(repo), fork.oid(str(repo), "write-tree"), parents, "1700000000", "x")

        patched = snapshot({"engine": "upstream"}, [])
        # upstream's own README below ours may hold paths the private-text check would refuse in our words
        front = (f"BC Radiance 0.0.0 at tree/bc-radiance-0.0.0 {text}\n\n[Source at this tag](x/tree/bc-radiance-0.0.0)"
                 "\n\nBundle not yet attached.\n\nupstream forbiddenword\n")
        head = snapshot({"README.md": front}, [patched])
        fork.git(str(repo), "tag", "bc-radiance-0.0.0", head)
        fork.git(str(repo), "update-ref", "refs/heads/bc/v1.0.0", head)
        return str(repo)

    def push(self, text, source, repo=None):
        return follow.follow(self.root, repo or self.generated(text), source, self.hosts)

    def test_both_hosts_get_it_and_the_branch_only_moves_forward(self):
        first = self.main_commit("one")
        a = self.push("words", first)
        self.assertEqual(a["pushed"], ["FORGE", "GITHUB"])
        page = fork.git(self.hosts["FORGE"], "show", "bc/v1.0.0:README.md").decode()
        self.assertEqual(page, f"BigCherry main at {first[:12]}, not a release at tree/{first} words\n\nupstream forbiddenword\n")
        self.assertEqual(self.push("words", first)["pushed"], [])
        second = self.main_commit("two")
        b = self.push("new words", second)
        self.assertEqual(fork.oid(self.hosts["GITHUB"], "rev-parse", "bc/v1.0.0^"), a["commit"])
        self.assertIn("later", self.push("words", first)["skipped"])
        self.assertEqual(fork.oid(self.hosts["GITHUB"], "rev-parse", "bc/v1.0.0"), b["commit"])

    def test_only_pages_need_no_build(self):
        repo = self.generated("words")
        mirror = self.hosts["FORGE"]
        self.assertTrue(follow.needs_build(repo, mirror))  # no branch yet
        self.push("words", self.main_commit("one"), repo)
        self.assertFalse(follow.needs_build(self.generated("other words"), mirror))
        changed = self.generated("words")
        (Path(changed) / "engine").write_text("patched again")
        fork.git(changed, "add", "engine")
        head = fork.commit(changed, fork.oid(changed, "write-tree"), [fork.oid(changed, "rev-parse", "bc-radiance-0.0.0^{commit}")],
                           "1700000000", "x")
        fork.git(changed, "tag", "-f", "bc-radiance-0.0.0", head)
        self.assertTrue(follow.needs_build(changed, mirror))

    def test_a_private_word_and_a_hand_made_commit_stop_it(self):
        first = self.main_commit("one")
        with self.assertRaises(ValueError):
            self.push("forbiddenword", first)
        self.assertEqual(sync.read_refs(self.hosts["FORGE"], self.hosts["FORGE"]), {})
        repo = self.generated("words")
        fork.git(repo, "push", "-q", self.hosts["FORGE"], "bc-radiance-0.0.0^{commit}:refs/heads/bc/v1.0.0")
        with self.assertRaisesRegex(ValueError, "not made from BigCherry"):
            self.push("words", first)

    def test_the_publisher_knows_a_branch_that_follows_main(self):
        repo = self.generated("words")
        self.push("words", self.main_commit("one"), repo)
        self.assertTrue(sync.followed(repo, fork.oid(self.hosts["FORGE"], "rev-parse", "bc/v1.0.0")))
        release = fork.commit(repo, fork.oid(repo, "rev-parse", "bc-radiance-0.0.0^{tree}"), [], "1700000000",
                              "r\n\nBigCherry-Release: bc-radiance-1.0.0\nBigCherry-Commit: abc\n")
        self.assertFalse(sync.followed(repo, release))
        self.assertFalse(sync.followed(repo, fork.oid(repo, "rev-parse", "bc-radiance-0.0.0^{commit}")))
        self.assertFalse(sync.followed(repo, None))


if __name__ == "__main__":
    unittest.main()
