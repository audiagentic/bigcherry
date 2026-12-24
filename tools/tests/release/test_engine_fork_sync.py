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
        self.hosts = {k: str(self.bare(k)) for k in ("github", "codeberg")}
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
        self.assertEqual(self.refs("github"), self.refs("codeberg"))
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
        self.assertEqual(self.refs("github"), self.refs("codeberg"))

    def test_unreachable_and_recovery(self):
        hosts = {**self.hosts, "codeberg": str(self.root / "absent")}
        self.assertTrue(self.run_pass(hosts)["errors"])
        self.assertEqual(len(self.calls), 5)
        self.assertFalse(self.run_pass()["errors"])
        self.assertEqual(self.refs("github"), self.refs("codeberg"))

    def test_foreign_heads(self):
        self.run_pass(batch=self.batch[:1])
        remote = self.hosts["codeberg"]
        for ref in [sync.MAIN, self.batch[0].branch]:
            with self.subTest(ref=ref):
                was = self.refs("codeberg")[ref]
                foreign = commit(
                    remote,
                    oid(remote, "rev-parse", was + "^{tree}"),
                    [was],
                    "1700000003",
                    "foreign",
                )
                git(remote, "update-ref", ref, foreign)
                self.assertTrue(self.run_pass(batch=self.batch[:2])["errors"])
                self.assertEqual(self.refs("codeberg")[ref], foreign)
                git(remote, "update-ref", ref, was)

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
        self.assertIn(self.batch[-1].ref, self.refs("codeberg"))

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
        self.run_pass({"codeberg": self.hosts["codeberg"]})
        self.assertFalse(self.run_pass()["errors"])
        self.assertEqual(len(self.calls), 5)
        self.assertEqual(self.refs("github"), self.refs("codeberg"))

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
