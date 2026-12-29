"""Real local Git transports only."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bigcherry.release import engine_fork_sync as sync
from bigcherry.release.engine_fork import commit, git, oid, release_objects


class Reconcile(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.up = self.bare("up")
        self.hosts = {k: str(self.bare(k)) for k in ("github", "forge")}
        tree = git(self.up, "mktree", data=b"").decode().strip()
        self.one = commit(self.up, tree, [], "1700000000", "one")
        self.two = commit(self.up, tree, [self.one], "1700000001", "two")
        git(self.up, "tag", "v1", self.one)
        git(self.up, "tag", "v2", self.two)
        self.batch = [
            sync.Release(f"bc-radiance-1.0.{i}", pin, self.one, f"BC Radiance r{i}")
            for i, pin in enumerate(["v1", "v1", "v1", "v2", "v1"])
        ]
        self.calls = []
        self.counter = 0
        terms = patch(
            "bigcherry.forbidden_terms.configured_terms", return_value=["privateword"]
        )
        terms.start()
        self.addCleanup(terms.stop)

    def bare(self, name):
        git(self.root, "init", "-q", "--bare", name)
        return self.root / name

    def create(self, repo, r, skipped):
        self.calls.append(r.tag)
        pin = self.one if r.pin == "v1" else self.two
        previous = oid(repo, "for-each-ref", "--format=%(objectname)", r.branch)
        data = json.dumps(
            {
                "release": r.tag,
                "commit": r.commit,
                "upstream_commit": pin,
                "skipped": skipped,
            }
        ).encode()
        blob = git(repo, "hash-object", "-w", "--stdin", data=data).decode().strip()
        git(
            repo,
            "update-index",
            "--add",
            "--cacheinfo",
            "100644",
            blob,
            "bigcherry/publication.json",
        )
        tree = oid(repo, "write-tree")
        head, tag = release_objects(
            self.up,
            repo,
            r.commit,
            r.tag,
            r.branch,
            previous,
            pin,
            tree,
            "https://example.org",
            "none",
            r.title,
        )
        git(repo, "update-ref", r.branch, head)
        return {"commit": head, "annotated": tag}

    def run_pass(self, hosts=None, batch=None, create=None, **kwargs):
        self.counter += 1
        return sync.reconcile(
            self.bare(str(self.counter)),
            self.up,
            hosts or self.hosts,
            batch or self.batch,
            create or self.create,
            **kwargs,
        )

    def refs(self, key):
        return sync.read_refs(self.up, self.hosts[key])

    def test_delayed_second_host_and_late_old_pin(self):
        first = {"github": self.hosts["github"]}
        self.assertFalse(self.run_pass(first)["errors"])
        self.assertEqual(len(self.calls), 5)
        self.assertFalse(self.run_pass()["errors"])
        self.assertEqual(len(self.calls), 5)
        self.assertEqual(self.refs("github"), self.refs("forge"))
        self.assertEqual(self.refs("github")[sync.MAIN], self.two)
        with patch.object(sync, "push", side_effect=AssertionError):
            self.assertEqual(
                self.run_pass(), {"errors": [], "pending": [], "skipped": []}
            )

    def test_interrupted_after_one_write(self):
        original = sync.push

        def stop(*args):
            original(*args)
            raise InterruptedError

        with patch.object(sync, "push", stop), self.assertRaises(InterruptedError):
            self.run_pass()
        self.assertFalse(self.run_pass()["errors"])
        self.assertEqual(len(self.calls), 5)
        self.assertEqual(self.refs("github"), self.refs("forge"))

    def test_unreachable_and_recovery(self):
        hosts = {**self.hosts, "forge": str(self.root / "absent")}
        self.assertTrue(self.run_pass(hosts)["errors"])
        self.assertEqual(len(self.calls), 5)
        self.assertFalse(self.run_pass()["errors"])
        self.assertEqual(self.refs("github"), self.refs("forge"))

    def test_foreign_heads(self):
        self.run_pass(batch=self.batch[:1])
        remote = self.hosts["forge"]
        for ref in [sync.MAIN, self.batch[0].branch]:
            with self.subTest(ref=ref):
                was = self.refs("forge")[ref]
                foreign = commit(
                    remote,
                    oid(remote, "rev-parse", was + "^{tree}"),
                    [was],
                    "1700000003",
                    "foreign",
                )
                git(remote, "update-ref", ref, foreign)
                self.assertTrue(self.run_pass(batch=self.batch[:2])["errors"])
                self.assertEqual(self.refs("forge")[ref], foreign)
                git(remote, "update-ref", ref, was)

    def test_a_followed_branch_is_moved_on_no_host(self):
        self.run_pass(batch=self.batch[:1])
        branch = self.batch[0].branch
        released = self.refs("github")[branch]
        remote = self.hosts["forge"]
        followed = commit(remote, oid(remote, "rev-parse", released + "^{tree}"), [released], "1700000003",
                          "BigCherry main abc\n\nBigCherry-Commit: abc\n")
        git(remote, "update-ref", branch, followed)
        self.assertFalse(self.run_pass(batch=self.batch[:2])["errors"])
        self.assertEqual(self.refs("forge")[branch], followed)
        self.assertEqual(self.refs("github")[branch], released)
        for host in self.hosts:
            self.assertIn(self.batch[1].ref, self.refs(host))

    def test_a_followed_host_that_fails_mid_pass_still_holds_the_branch(self):
        self.run_pass(batch=self.batch[:1])
        branch = self.batch[0].branch
        released = self.refs("github")[branch]
        remote = self.hosts["forge"]
        followed = commit(remote, oid(remote, "rev-parse", released + "^{tree}"), [released], "1700000003",
                          "BigCherry main abc\n\nBigCherry-Commit: abc\n")
        git(remote, "update-ref", branch, followed)
        original = sync.push

        def fail_forge(repo, target, updates):
            if target == remote:
                raise ValueError("push refused")
            original(repo, target, updates)

        with patch.object(sync, "push", fail_forge):
            self.assertTrue(self.run_pass(batch=self.batch[:3])["errors"])
        self.assertEqual(self.refs("forge")[branch], followed)
        self.assertEqual(self.refs("github")[branch], released)

    def test_tag_disagreement(self):
        self.run_pass()
        git(self.hosts["github"], "update-ref", self.batch[0].ref, self.one)
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.run_pass()

    def test_status_and_preview(self):
        with patch.object(sync, "push", side_effect=AssertionError):
            self.assertTrue(self.run_pass(status=True)["pending"])
            self.assertFalse(self.calls)
            self.assertTrue(self.run_pass(dry_run=True)["pending"])
            self.assertEqual(len(self.calls), 5)
        self.assertFalse(self.refs("github"))

    def test_lock(self):
        with sync.lock(self.root) as a, sync.lock(self.root) as b:
            self.assertTrue(a)
            self.assertFalse(b)

    def test_unsafe_writes(self):
        for name in ["+main", "--force", "--delete", "--mirror", "", ":main"]:
            with self.assertRaises(ValueError):
                sync.push(self.up, self.hosts["github"], {name: self.one})
        for obj in ("", "0" * 40):
            with (
                self.subTest(obj=obj),
                patch.object(sync, "git", side_effect=AssertionError),
                self.assertRaises(ValueError),
            ):
                sync.push(self.up, self.hosts["github"], {sync.MAIN: obj})

    def test_changed_upstream_tag(self):
        self.run_pass(batch=self.batch[:4])
        remote = self.hosts["github"]
        git(remote, "update-ref", "refs/tags/v1", self.two)
        before = self.refs("github")
        self.assertTrue(self.run_pass()["errors"])
        self.assertEqual(before, self.refs("github"))
        self.assertIn(self.batch[-1].ref, self.refs("forge"))

    def test_skip_failed_check_then_resume(self):
        def skip(repo, r, skipped):
            if r == self.batch[1]:
                raise sync.generator.PublicationError("private text in publication")
            return self.create(repo, r, skipped)

        failed = self.run_pass(create=skip)
        self.assertIn("private text in publication", failed["errors"][0])
        self.assertEqual(failed["skipped"], [self.batch[1].tag])
        later = self.batch[2]
        info = json.loads(
            git(self.hosts["github"], "show", later.ref + ":bigcherry/publication.json")
        )
        self.assertEqual(info["skipped"], [self.batch[1].tag])
        with patch.object(sync, "push", side_effect=AssertionError):
            for status in (False, True):
                result = self.run_pass(status=status)
                self.assertEqual(
                    result,
                    {"errors": [], "pending": [], "skipped": [self.batch[1].tag]},
                )
        self.assertEqual(len(self.calls), 4)

    def test_release_selection(self):
        from datetime import UTC, datetime
        from types import SimpleNamespace

        root = self.root / "project"
        git(self.root, "init", "-q", root)
        directory = root / "engines" / "radiance"
        directory.mkdir(parents=True)
        (directory / "recipes.toml").write_text('pinned-version = "1"')

        def release(i, configured, hour, assets):
            tag = self.batch[i].tag
            (directory / "engine.toml").write_text("[fork]" if configured else "")
            git(root, "add", "engines")
            git(
                root,
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.org",
                "commit",
                "-qm",
                tag,
                "--allow-empty",
            )
            git(root, "tag", tag)
            return {
                "tag_name": tag,
                "name": tag,
                "assets": assets,
                "draft": False,
                "published_at": f"2026-01-01T{hour:02}:00:00Z",
            }

        bundle = "bigcherryrad-" + "a" * 32
        pages = [
            release(0, False, 0, []),
            release(1, True, 1, []),
            release(2, True, 2, []),
            release(3, True, 3, [{"name": bundle + ".tar.gz"}]),
        ]
        ctx = SimpleNamespace(project_root=root, engine="radiance")
        result = list(
            sync.wanted_releases(ctx, pages[::-1], datetime(2026, 1, 2, 1, tzinfo=UTC))
        )
        self.assertEqual([r.tag for r in result], [self.batch[1].tag])
        ready = list(
            sync.wanted_releases(ctx, pages[::-1], datetime(2026, 1, 2, 2, tzinfo=UTC))
        )
        self.assertEqual([r.tag for r in ready], [r.tag for r in self.batch[1:4]])
        self.assertEqual(ready[-1].receipt, bundle + ".receipt.json")
        pages[1]["draft"] = True
        pages[2]["draft"] = True
        eligible = list(
            sync.wanted_releases(ctx, pages, datetime(2026, 1, 1, 4, tzinfo=UTC))
        )
        self.assertEqual([r.tag for r in eligible], [self.batch[3].tag])

    def test_release_pages_reads_one_object_a_line(self):
        output = b'{"tag_name":"a","body":"x\\ny"}\n{"tag_name":"b"}\n'
        with patch.object(sync.subprocess, "check_output", return_value=output) as call:
            pages = sync.release_pages()
        self.assertEqual([p["tag_name"] for p in pages], ["a", "b"])
        self.assertNotIn("--slurp", call.call_args.args[0])

    def test_credentials_rejected(self):
        with self.assertRaises(ValueError):
            sync.address("https://user:secret@example.org/org/fork")

    def test_missing_one_tag_on_one_host(self):
        self.run_pass(batch=self.batch[:2])
        self.run_pass({"forge": self.hosts["forge"]})
        self.assertFalse(self.run_pass()["errors"])
        self.assertEqual(len(self.calls), 5)
        self.assertEqual(self.refs("github"), self.refs("forge"))

    def test_unrecorded_gap_never_moves_branch_backwards(self):
        self.assertFalse(self.run_pass(batch=[self.batch[1]])["errors"])
        current = self.refs("github")
        with self.assertRaisesRegex(ValueError, "unrecorded gap"):
            self.run_pass(batch=self.batch[:2])
        self.assertEqual(current, self.refs("github"))
        self.assertEqual(len(self.calls), 1)

    def test_transient_failure_does_not_skip_release(self):
        def offline(*args):
            raise OSError

        self.assertTrue(self.run_pass(create=offline)["errors"])
        self.assertFalse(self.refs("github"))
        self.assertFalse(self.run_pass()["errors"])
        self.assertEqual(len(self.calls), 5)

    def test_a_host_whose_main_is_a_newer_upstream_release_is_published_and_main_stays(self):
        tree = git(self.up, "mktree", data=b"").decode().strip()
        newer = commit(self.up, tree, [self.two], "1700000002", "2.0")
        git(self.up, "tag", "v3.0.0", newer)
        git(self.up, "push", "-q", self.hosts["forge"], f"{newer}:{sync.MAIN}")
        self.assertFalse(self.run_pass()["errors"])
        self.assertEqual(self.refs("forge")[sync.MAIN], newer)
        self.assertEqual(self.refs("forge")[self.batch[-1].ref], self.refs("github")[self.batch[-1].ref])


class SyncUpstream(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.bare("source")
        self.hosts = {k: str(self.bare(k)) for k in ("FORGE", "GITHUB")}
        self.tree = git(self.source, "mktree", data=b"").decode().strip()
        self.commits, parent = [], []
        for number in range(3):
            parent = [commit(self.source, self.tree, parent, str(1700000000 + number), str(number))]
            self.commits += parent
        for name, at in (("v1.0.0", 0), ("v1.1.0", 1), ("v1.2.0-rc1", 2)):
            git(self.source, "tag", name, self.commits[at])
        git(self.source, "update-ref", sync.MAIN, self.commits[2])
        for remote in self.hosts.values():
            git(self.source, "push", "-q", remote, f"{self.commits[0]}:{sync.MAIN}", "refs/tags/v1.0.0")
        self.counter = 0

    def bare(self, name):
        git(self.root, "init", "-q", "--bare", name)
        return self.root / name

    def run_sync(self, **kwargs):
        self.counter += 1
        return sync.sync_upstream(self.bare(str(self.counter)), str(self.source), self.hosts, **kwargs)

    def refs(self, key):
        return sync.read_refs(self.source, self.hosts[key])

    def test_dry_run_lists_and_pushes_nothing(self):
        before = self.refs("FORGE")
        result = self.run_sync(dry_run=True)
        self.assertEqual(sorted(result["pushed"]["FORGE"]), [sync.MAIN, "refs/tags/v1.1.0"])
        self.assertEqual(self.refs("FORGE"), before)

    def test_new_release_reaches_both_hosts_once_and_a_pre_release_does_not(self):
        self.assertFalse(self.run_sync()["errors"])
        for host in self.hosts:
            self.assertEqual(self.refs(host)[sync.MAIN], self.commits[1])
            self.assertIn("refs/tags/v1.1.0", self.refs(host))
            self.assertNotIn("refs/tags/v1.2.0-rc1", self.refs(host))
        self.assertEqual(self.run_sync(), {"errors": [], "pushed": {}})

    def test_main_is_never_moved_back(self):
        git(self.source, "push", "-q", self.hosts["FORGE"], f"{self.commits[2]}:{sync.MAIN}")
        self.assertFalse(self.run_sync()["errors"])
        self.assertEqual(self.refs("FORGE")[sync.MAIN], self.commits[2])

    def test_a_foreign_main_or_a_changed_tag_leaves_that_host_alone(self):
        remote = self.hosts["FORGE"]
        foreign = commit(Path(remote), self.tree, [self.commits[0]], "1700000009", "foreign")
        git(Path(remote), "update-ref", sync.MAIN, foreign)
        git(Path(self.hosts["GITHUB"]), "tag", "-f", "v1.0.0", self.commits[0])
        result = self.run_sync()
        self.assertEqual(result["errors"], ["FORGE: foreign main"])
        self.assertEqual(self.refs("FORGE")[sync.MAIN], foreign)
        git(Path(self.hosts["GITHUB"]), "fetch", "-q", str(self.source), self.commits[1])
        git(Path(self.hosts["GITHUB"]), "tag", "-f", "v1.0.0", self.commits[1])
        self.assertIn("GITHUB: tag differs from upstream: refs/tags/v1.0.0", self.run_sync()["errors"])
