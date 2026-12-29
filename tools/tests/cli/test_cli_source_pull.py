"""cmd_pull's --source ref resolution (legacy recipe removal plan).

gpt-dev-agent-reviewed design, dev-gpt-agent gateway session
ses_5307d9c58ec645cb: "pull needs the source REF, not build/platform --
resolve the v2 source name, read ref from cfg.sources[source] directly."

Exercises only the ref-resolution branch in isolation (mocking every git/
network side effect) -- the git-mutating behavior itself is already
covered by RepinAndPullGuardTests in test_pin_status.py, which this test
does not duplicate.
"""

from __future__ import annotations

import sys
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bigcherry.cli import source as cli_source  # noqa: E402


_RECIPES_TOML = """\
version = 2
engine = "llamacpp"
pinned = "b10705"

[patch-set.framework]
patches = []
required-state = "validated"

[source.bigcherry]
ref = "pinned"
overlay = true
patch-sets = ["framework"]

[source.pinned-elsewhere]
ref = "b9999"
overlay = false
patch-sets = []

[build.record]
"""


class PullSourceRefResolutionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="bigcherry-pull-source-test-")
        self.addCleanup(self._tmp.cleanup)
        # shared work state defaults to the primary checkout; this test has none, so it names its own
        work = mock.patch.dict(os.environ, {"BC_WORK_ROOT": str(Path(self._tmp.name) / "work")})
        work.start()
        self.addCleanup(work.stop)
        # the recipes file of the engine, where its declaration puts it
        self.recipes_path = Path(self._tmp.name) / "config" / "recipes.toml"
        self.recipes_path.parent.mkdir()
        self.recipes_path.write_text(_RECIPES_TOML, encoding="utf-8")

    def _args(self, **kwargs):
        # an explicit checkout: REPO_ROOT is patched to a plain temp directory, which has no primary checkout to
        # derive the default vendor location from
        base = {"engine": "llamacpp", "llama_root": str(Path(self._tmp.name) / "vendor" / "llama.cpp"), "ref": None, "source": None,
                "full": False}
        base.update(kwargs)
        return Namespace(**base)

    def test_local_tag_matching_pinned_commit_works_offline(self):
        from bigcherry.source.upstream import _git

        args = self._args(ref="b10705")
        root = Path(args.llama_root)
        root.mkdir(parents=True)
        _git(root, "init", "-q")
        _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "base")
        _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "tag", "-a", "b10705", "-m", "release")
        _git(root, "remote", "add", "origin", str(root.parent / "unreachable"))
        sha = _git(root, "rev-parse", "HEAD").strip()
        self.recipes_path.write_text(_RECIPES_TOML.replace("b10705", sha), encoding="utf-8")
        with (
            mock.patch.object(cli_source.pin_release, "uncommitted_pin_change", return_value=None),
            mock.patch.object(cli_source.pin_transition, "marker_path", return_value=root / "absent"),
            mock.patch.object(cli_source.paths, "REPO_ROOT", Path(self._tmp.name)),
            mock.patch.object(cli_source, "_run_network", side_effect=AssertionError("unexpected fetch")),
            mock.patch.object(cli_source.releases, "record_for_checkout") as record,
        ):
            record.return_value.revision = sha
            self.assertEqual(cli_source.cmd_pull(args), 0)
        self.assertFalse(cli_source.upstream.pinned_locally(root, "b10705", "0" * 40))

    def test_source_with_pinned_ref_resolves_to_cfg_pinned(self):
        resolved_refs = []

        def fake_resolve_ref(ref, url):
            resolved_refs.append(ref)
            return ref

        with mock.patch("bigcherry.cli.source.pin_release.uncommitted_pin_change", return_value=None), \
                mock.patch("bigcherry.cli.source.pin_transition.committed_state"), \
                mock.patch("bigcherry.cli.source.paths.REPO_ROOT", Path(self._tmp.name)), \
                mock.patch("bigcherry.cli.source.upstream.resolve_ref", side_effect=fake_resolve_ref), \
                mock.patch("bigcherry.cli.source.upstream.clear_stale_locks", return_value=[]), \
                mock.patch("bigcherry.cli.source.upstream.ensure_ref", return_value="b10705"), \
                mock.patch("bigcherry.cli.source._run"), \
                mock.patch("bigcherry.cli.source.releases.record_for_checkout") as record_for, \
                mock.patch.object(Path, "exists", return_value=True):
            record_for.return_value.revision = "deadbeef"
            record_for.return_value.release_tag = "b10705"
            cli_source.cmd_pull(self._args(source="bigcherry"))

        # source.bigcherry has ref="pinned" -> must resolve through
        # cfg.pinned ("b10705"), the same convention campaign/source.py
        # itself uses, not the literal string "pinned".
        self.assertEqual(resolved_refs, ["b10705"])

    def test_source_with_explicit_ref_uses_that_ref_not_the_pin(self):
        resolved_refs = []

        def fake_resolve_ref(ref, url):
            resolved_refs.append(ref)
            return ref

        with mock.patch("bigcherry.cli.source.pin_release.uncommitted_pin_change", return_value=None), \
                mock.patch("bigcherry.cli.source.pin_transition.committed_state"), \
                mock.patch("bigcherry.cli.source.paths.REPO_ROOT", Path(self._tmp.name)), \
                mock.patch("bigcherry.cli.source.upstream.resolve_ref", side_effect=fake_resolve_ref), \
                mock.patch("bigcherry.cli.source.upstream.clear_stale_locks", return_value=[]), \
                mock.patch("bigcherry.cli.source.upstream.ensure_ref", return_value="b9999"), \
                mock.patch("bigcherry.cli.source._run"), \
                mock.patch("bigcherry.cli.source.releases.record_for_checkout") as record_for, \
                mock.patch.object(Path, "exists", return_value=True):
            record_for.return_value.revision = "deadbeef"
            record_for.return_value.release_tag = "b9999"
            cli_source.cmd_pull(self._args(source="pinned-elsewhere"))

        self.assertEqual(resolved_refs, ["b9999"])

    def test_unknown_source_fails_closed(self):
        with mock.patch("bigcherry.cli.source.pin_release.uncommitted_pin_change", return_value=None), \
                mock.patch("bigcherry.cli.source.pin_transition.committed_state"), \
                mock.patch("bigcherry.cli.source.paths.REPO_ROOT", Path(self._tmp.name)):
            rc = cli_source.cmd_pull(self._args(source="not-a-real-source"))
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
