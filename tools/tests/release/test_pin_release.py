"""pin-release: version pinning, PR publication, resume behavior and dry-run reporting."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bigcherry.core import engines, paths  # noqa: E402
from bigcherry.release import notes as _notes  # noqa: E402
from bigcherry.release import pin_release as _pr  # noqa: E402

_CONFIG = _notes.ReleaseConfig(
    engine="llamacpp", upstream_name="llama.cpp",
    tag_prefix="bc-", notes_dir="docs/releases/notes", ledger="ledger.ndjson", release_records="releases",
    recipes="config/recipes.toml", patches="engines/llamacpp/patches",
    build_patch_sets=(), fallback_prefixes=(), version_source="build-tag", owned_paths=(), ledger_sections=(),
)

_RELEASE_CONFIG = """\
{
  "packages": {
    "engines/llamacpp": {
      "release-type": "simple",
      "component": "bc-llamacpp",
      "changelog-path": "CHANGELOG.md"
    },
    ".": {
      "release-type": "simple",
      "component": "bc-platform",
      "changelog-path": "docs/releases/PLATFORM_CHANGELOG.md"
    }
  }
}
"""


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()



def _radiance_pin() -> tuple[str, str]:
    """radiance's pin and its release version, as the recipes declare them (they move with every bump)."""
    raw = tomllib.loads(engines.load(paths.REPO_ROOT, "radiance").recipes_path(paths.REPO_ROOT).read_text(encoding="utf-8"))
    return raw["pinned"], raw["pinned-version"]


class PinReleaseTests(unittest.TestCase):
    def _repo(self, td: str) -> Path:
        root = Path(td)
        _git(root, "init", "-q", "-b", "work")
        _git(root, "config", "user.email", "t@example.invalid")
        _git(root, "config", "user.name", "t")
        (root / "releases").mkdir()
        (root / "releases" / "b11474.json").write_text(json.dumps({"release_tag": "b11474", "notes": ""}), encoding="utf-8")
        (root / "releases" / "pin-transition-llamacpp.json").write_text("{}", encoding="utf-8")
        for engine in ("llamacpp", "radiance"):
            declaration = root / "engines" / engine / "engine.toml"
            declaration.parent.mkdir(parents=True)
            declaration.write_text((paths.REPO_ROOT / "engines" / engine / "engine.toml").read_text(encoding="utf-8"),
                                   encoding="utf-8")
        (root / "release-please-config.json").write_text(_RELEASE_CONFIG, encoding="utf-8")
        (root / ".release-please-manifest.json").write_text(
            json.dumps({"engines/llamacpp": "11402.0.0", ".": "1.1.0"}, indent=2) + "\n", encoding="utf-8")
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "-m", "seed")
        return root

    def _plan(self, root: Path) -> _pr.Plan:
        with mock.patch.object(_notes, "load_config", return_value=_CONFIG):
            return _pr.make_plan(root, "llamacpp", "b11474")

    def test_plan_names(self):
        with tempfile.TemporaryDirectory() as td:
            plan = self._plan(self._repo(td))
            self.assertEqual((plan.build, plan.release_tag, plan.version, plan.branch),
                             (11474, "bc-11474.0.0", "11474.0.0", "work"))

    def test_a_squash_merged_notes_commit_still_names_its_version(self):
        """GitHub appends ' (#N)' to a squash-merged subject; the release version must not."""
        with tempfile.TemporaryDirectory() as td:
            root = self._repo(td)
            _git(root, "commit", "-q", "--allow-empty", "-m", "chore: release notes bc-11474.0.0 (#296)")
            self.assertEqual(self._plan(root).version, "11474.0.0")

    def test_plan_rejects_other_tags_and_main(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._repo(td)
            with mock.patch.object(_notes, "load_config", return_value=_CONFIG):
                with self.assertRaises(_pr.PinReleaseError):
                    _pr.make_plan(root, "llamacpp", "v1.2.3")
                _git(root, "checkout", "-q", "-b", "main")
                with self.assertRaises(_pr.PinReleaseError):
                    _pr.make_plan(root, "llamacpp", "b11474")

    def test_an_engine_without_a_release_package_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._repo(td)
            with self.assertRaisesRegex(_pr.PinReleaseError, "no package 'engines/radiance'"):
                _pr.make_plan(root, "radiance", "b11474")
            with self.assertRaises(_pr.PinReleaseError):
                _pr.run(root, "radiance", "b11474", "", dry_run=True, log=lambda _line: None)

    def test_radiance_plans_the_upstream_version_as_major(self):
        pin, _ = _radiance_pin()
        config = _notes.load_config(paths.REPO_ROOT, "radiance")
        major = _notes.pin_version(paths.REPO_ROOT, config, pin).major
        with mock.patch.object(_pr, "_git", side_effect=lambda root, *a, check=True: "feat/x" if a[0] == "rev-parse" else ""):
            plan = _pr.make_plan(paths.REPO_ROOT, "radiance", pin, allow_existing=True)
        self.assertEqual((plan.build, plan.version, plan.release_tag), (major, f"{major}.0.0", f"bc-radiance-{major}.0.0"))
        with mock.patch.object(_pr, "_git", side_effect=lambda root, *a, check=True: "feat/x" if a[0] == "rev-parse" else ""):
            plan = _pr.make_plan(paths.REPO_ROOT, "radiance", pin, version=f"{major}.1.2")
        self.assertEqual(plan.release_tag, f"bc-radiance-{major}.1.2")
        with self.assertRaises(_pr.PinReleaseError):  # a llama.cpp tag is not radiance's pin
            _pr.make_plan(paths.REPO_ROOT, "radiance", "b11474")
        with self.assertRaises(_pr.PinReleaseError):  # not the pinned revision
            _pr.make_plan(paths.REPO_ROOT, "radiance", "0123456789ab")

    def test_pin_version_by_version_source(self):
        radiance, llama = _notes.load_config(paths.REPO_ROOT, "radiance"), _notes.load_config(paths.REPO_ROOT, "llamacpp")
        pin, version = _radiance_pin()
        self.assertEqual(_notes.pin_version(paths.REPO_ROOT, radiance, pin).label, version)
        # the pinned version's tag names the same pin (it keys the release record); another tag does not
        self.assertEqual(_notes.pin_version(paths.REPO_ROOT, radiance, f"v{version}").label, version)
        with self.assertRaises(_notes.ReleaseNotesError):
            _notes.pin_version(paths.REPO_ROOT, radiance, "v0.0.1")
        self.assertEqual(_notes.pin_version(paths.REPO_ROOT, llama, "b11552"), _notes.PinVersion(11552, "b11552"))
        with self.assertRaises(_notes.ReleaseNotesError):
            _notes.pin_version(paths.REPO_ROOT, llama, "48f7b8eb6d70")

    def test_radiance_cli_reads_summary_file_and_passes_it_to_release(self):
        from bigcherry.cli import main as _cli

        with tempfile.TemporaryDirectory() as td:
            summary_file = Path(td) / "public.md"
            summary_file.write_text("## Changes\n\n- Verified release.\n", encoding="utf-8")
            argv = ["--engine", "radiance", "pin-release", "v1.16.0",
                    "--evidence", "test hardware PASS", "--summary", "@" + str(summary_file)]
            args = _cli.build_parser().parse_args(argv)
            args.engine = args.global_engine  # Normalised by the CLI entrypoint.
            with mock.patch.object(_pr, "run", return_value=0) as release:
                self.assertEqual(_cli.cmd_pin_release(args), 0)
            self.assertEqual(release.call_args.kwargs["public_summary"],
                             "## Changes\n\n- Verified release.\n")
            args.summary = "@" + str(summary_file.with_name("not-found.md"))
            with mock.patch.object(_pr, "run") as release:
                with mock.patch("sys.stderr"):
                    self.assertEqual(_cli.cmd_pin_release(args), 2)
                release.assert_not_called()

    def test_radiance_record_requires_a_public_summary_and_preserves_audit(self):
        from dataclasses import replace

        with tempfile.TemporaryDirectory() as td:
            root = self._repo(td)
            plan = replace(self._plan(root), engine="radiance")
            with self.assertRaisesRegex(_pr.PinReleaseError, "public_summary"):
                _pr.phase_record(plan, "VERDICT consistent", "Hardware gate PASS")
            self.assertEqual(_git(root, "status", "--porcelain"), "")
            summary = "## Changes\n\n- Remote experts and serving config."
            self.assertTrue(_pr.phase_record(plan, "VERDICT consistent", "Hardware gate PASS", summary))
            record = json.loads((root / "releases/b11474.json").read_text(encoding="utf-8"))
            self.assertNotIn("runtime_assets", record)          # the runtime bundle is CI's, attached to the tag
            self.assertEqual(record["public_summary"], summary)
            self.assertIn("Hardware gate PASS", record["notes"])
            self.assertIn("VERDICT consistent", record["notes"])
            self.assertFalse(_pr.phase_record(plan, "", "", ""))
            with self.assertRaisesRegex(_pr.PinReleaseError, "different public_summary"):
                _pr.phase_record(plan, "", "", "## Changes\n\n- Changed after recording.")

    def test_radiance_resume_can_add_summary_without_repeating_hardware_evidence(self):
        from dataclasses import replace

        with tempfile.TemporaryDirectory() as td:
            root = self._repo(td)
            plan = replace(self._plan(root), engine="radiance")
            path = root / "releases/b11474.json"
            source_note = "release 11474.0.0\nhardware evidence: already committed"
            path.write_text(json.dumps({"notes": source_note}), encoding="utf-8")
            _git(root, "add", str(path.relative_to(root)))
            _git(root, "commit", "-q", "-m", "record complete without public summary")
            summary = "## Changes\n\n- A reviewed release note."
            self.assertTrue(_pr.phase_record(plan, "", "", summary))
            new = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(new["notes"], source_note)
            self.assertEqual(new["public_summary"], summary)
            self.assertFalse(_pr.phase_record(plan, "", "", ""))
            self.assertEqual(_git(root, "status", "--porcelain"), "")

    def test_record_needs_evidence_then_records_once(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._repo(td)
            plan = self._plan(root)
            with self.assertRaises(_pr.PinReleaseError):
                _pr.phase_record(plan, "VERDICT consistent", "")
            self.assertTrue((root / "releases" / "pin-transition-llamacpp.json").exists())
            self.assertTrue(_pr.phase_record(plan, "VERDICT consistent", "build b-x: smoke identical"))
            record = json.loads((root / "releases" / "b11474.json").read_text(encoding="utf-8"))
            self.assertIn("release 11474.0.0", record["notes"])
            self.assertIn("VERDICT consistent", record["notes"])
            self.assertIn("build b-x: smoke identical", record["notes"])
            self.assertFalse((root / "releases" / "pin-transition-llamacpp.json").exists())
            self.assertEqual(_git(root, "status", "--porcelain"), "")
            self.assertIn("bc-11474.0.0 bump complete", _git(root, "log", "-1", "--format=%s"))
            head = _git(root, "rev-parse", "HEAD")
            self.assertFalse(_pr.phase_record(plan, "VERDICT consistent", ""))
            self.assertEqual(head, _git(root, "rev-parse", "HEAD"))

    def test_notes_sets_release_as_on_llamacpp_only_and_commits_no_footer(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._repo(td)
            plan = self._plan(root)
            original_config = (root / "release-please-config.json").read_text(encoding="utf-8")

            def fake_write(repo_root, config, llama_tag, ref="HEAD", version=None):
                out = Path(repo_root) / "docs" / "releases" / "notes" / f"bc-{version}.md"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text("# notes\n", encoding="utf-8")
                return out

            with mock.patch.object(_notes, "load_config", return_value=_CONFIG), \
                    mock.patch.object(_notes, "write_notes", side_effect=fake_write):
                self.assertTrue(_pr.phase_notes(plan))
            text = (root / "release-please-config.json").read_text(encoding="utf-8")
            config = json.loads(text)
            self.assertEqual(config["packages"]["engines/llamacpp"]["release-as"], "11474.0.0")
            self.assertNotIn("release-as", config["packages"]["."])
            self.assertEqual(text.replace('      "release-as": "11474.0.0",\n', ""), original_config)
            self.assertNotIn("Release-As", _git(root, "log", "-1", "--format=%B"))
            head = _git(root, "rev-parse", "HEAD")
            self.assertFalse(_pr.phase_notes(plan))
            self.assertEqual(head, _git(root, "rev-parse", "HEAD"))

    def test_notes_refuses_conflicting_release_as_before_writing(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._repo(td)
            plan = self._plan(root)
            path = root / "release-please-config.json"
            path.write_text(path.read_text(encoding="utf-8").replace(
                '    "engines/llamacpp": {', '    "engines/llamacpp": {\n      "release-as": "999.0.0",'),
                encoding="utf-8")
            with mock.patch.object(_notes, "write_notes") as write:
                with self.assertRaisesRegex(_pr.PinReleaseError, "refusing to replace"):
                    _pr.phase_notes(plan)
            write.assert_not_called()

    def test_unpin_removes_release_as_and_is_noop_when_absent(self):
        pinned = _RELEASE_CONFIG.replace(
            '    "engines/llamacpp": {', '    "engines/llamacpp": {\n      "release-as": "11474.0.0",')
        unpinned, changed = _pr._set_release_as_text(pinned, "engines/llamacpp", None, "unpin", expected="11474.0.0")
        self.assertTrue(changed)
        self.assertEqual(unpinned, _RELEASE_CONFIG)
        again, changed = _pr._set_release_as_text(unpinned, "engines/llamacpp", None, "unpin", expected="11474.0.0")
        self.assertFalse(changed)
        self.assertEqual(again, unpinned)

    def test_plan_resumes_the_tagged_release_for_post_tag_phases(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._repo(td)
            (root / "resume.txt").write_text("resume\n", encoding="utf-8")
            _git(root, "add", "resume.txt")
            _git(root, "commit", "-q", "-m", "chore: release notes bc-11474.0.0")
            _git(root, "tag", "bc-11474.0.0")
            with mock.patch.object(_notes, "load_config", return_value=_CONFIG):
                plan = _pr.make_plan(root, "llamacpp", "b11474")
            self.assertEqual(plan.version, "11474.0.0")

    def test_versions_on_one_pin(self):
        self.assertEqual(_pr.next_version([], 11474, None), "11474.0.0")
        self.assertEqual(_pr.next_version(["11402.0.0", "b11474"], 11474, None), "11474.0.0")
        self.assertEqual(_pr.next_version(["11474.0.0"], 11474, "minor"), "11474.1.0")
        self.assertEqual(_pr.next_version(["11474.0.0", "11474.1.0"], 11474, "patch"), "11474.1.1")
        self.assertEqual(_pr.next_version(["11474.0.0", "11474.1.1"], 11474, "minor"), "11474.2.0")
        with self.assertRaises(_pr.PinReleaseError):
            _pr.next_version(["11474.0.0"], 11474, None)
        with self.assertRaises(_pr.PinReleaseError):
            _pr.next_version([], 11474, "minor")
        self.assertEqual(_notes.release_version(_notes.PinVersion(11474, "b11474")), "11474.0.0")
        self.assertEqual(_notes.release_version(_notes.PinVersion(11474, "b11474"), "11474.2.1"), "11474.2.1")
        with self.assertRaises(_notes.ReleaseNotesError):
            _notes.release_version(_notes.PinVersion(11474, "b11474"), "11402.1.0")

    def test_main_pushes_only_work_branch_and_opens_or_reuses_pr(self):
        plan = SimpleNamespace(repo_root=Path("/repo"), remote="origin", main="main", branch="work",
                               llama_tag="b11474", release_tag="bc-11474.0.0", version="11474.0.0",
                               upstream_name="llama.cpp")
        git_calls = []

        def fake_git(root, *args, check=True):
            git_calls.append(args)
            if args[:2] == ("status", "--porcelain"):
                return ""
            if args[:2] == ("rev-parse", "HEAD"):
                return "head"
            return ""

        ancestry = [
            SimpleNamespace(returncode=1, stdout="", stderr=""),
            SimpleNamespace(returncode=0, stdout="", stderr=""),
        ]

        def fake_run(root, *cmd, check=True, timeout=600):
            if cmd[:3] == ("git", "merge-base", "--is-ancestor"):
                return ancestry.pop(0)
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        pr = {"number": 7, "url": "u/7", "title": "build: release"}
        with mock.patch.object(_pr, "_git", side_effect=fake_git), \
                mock.patch.object(_pr, "_run", side_effect=fake_run), \
                mock.patch.object(_pr, "_ensure_pr", return_value=pr) as ensure, \
                mock.patch.object(_pr, "_wait_and_merge_pr") as merge:
            self.assertTrue(_pr.phase_main(plan))
        self.assertIn(("push", "-q", "origin", "HEAD:refs/heads/work"), git_calls)
        self.assertFalse(any("refs/heads/main" in arg for call in git_calls for arg in call))
        ensure.assert_called_once()
        merge.assert_called_once()

    def test_main_failing_check_stops_before_merge(self):
        plan = SimpleNamespace(repo_root=Path("/repo"))
        pr = {"number": 7, "url": "u/7"}
        failure = _pr.PinReleaseError("main", "required check conventional-title failed: u/check")
        with mock.patch.object(_pr, "_bring_pr_up_to_main"),                 mock.patch.object(_pr, "_wait_required_checks", side_effect=failure),                 mock.patch.object(_pr, "_run") as run:
            with self.assertRaisesRegex(_pr.PinReleaseError, "conventional-title failed"):
                _pr._wait_and_merge_pr(plan, pr, "main")
        run.assert_not_called()

    def test_ensure_pr_reuses_open_pr_from_same_branch(self):
        plan = SimpleNamespace(repo_root=Path("/repo"), main="main")
        existing = {"number": 9, "headRefName": "work", "title": "build: existing", "url": "u/9"}
        with mock.patch.object(_pr, "_pr_for_head", return_value=existing), mock.patch.object(_pr, "_run") as run:
            self.assertIs(_pr._ensure_pr(plan, "work", "build: new", "main", "body"), existing)
        run.assert_not_called()

    def test_unpin_phase_is_noop_when_main_is_already_clear(self):
        plan = SimpleNamespace(repo_root=Path("/repo"), remote="origin", main="main", version="11474.0.0",
                               release_tag="bc-11474.0.0", package="engines/llamacpp")
        calls = []

        def fake_git(root, *args, check=True):
            calls.append(args)
            if args[:2] == ("show", "origin/main:release-please-config.json"):
                return _RELEASE_CONFIG
            return ""

        with mock.patch.object(_pr, "_tag_exists", return_value=True), \
                mock.patch.object(_pr, "_git", side_effect=fake_git), \
                mock.patch.object(_pr, "_ensure_pr") as ensure:
            self.assertFalse(_pr.phase_unpin(plan))
        ensure.assert_not_called()

    def test_phase_order_has_unpin_before_sync(self):
        self.assertEqual(_pr.PHASES, ("gate", "record", "notes", "main", "release", "unpin", "sync"))

    def test_full_dry_run_uses_only_read_git_calls_when_release_is_done(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._repo(td)
            plan = self._plan(root)
            calls = []
            real_git = _pr._git

            def recording_git(repo_root, *args, check=True):
                calls.append(args)
                return real_git(repo_root, *args, check=check)

            lines = []
            with mock.patch.object(_pr, "_tag_exists", return_value=True), \
                    mock.patch.object(_pr, "_git", side_effect=recording_git), \
                    mock.patch.object(_pr, "_pr_for_head") as pr_for_head, \
                    mock.patch.object(_pr, "_release_pr") as release_pr:
                _pr._dry_run(plan, _pr.PHASES.index("sync"), lines.append)
            writes = {"push", "commit", "add", "rm", "merge", "worktree"}
            self.assertFalse(any(call and call[0] in writes for call in calls))
            pr_for_head.assert_not_called()
            release_pr.assert_not_called()
            self.assertTrue(any("release  already done" in line for line in lines))
            self.assertTrue(any("manifest engines/llamacpp: 11402.0.0" in line for line in lines))

    def test_dry_run_lists_concrete_early_phases_and_changes_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            root = self._repo(td)
            head = _git(root, "rev-parse", "HEAD")
            config = (root / "release-please-config.json").read_text(encoding="utf-8")
            lines = []
            with mock.patch.object(_notes, "load_config", return_value=_CONFIG):
                self.assertEqual(_pr.run(root, "llamacpp", "b11474", "", through="notes", dry_run=True, log=lines.append), 0)
            self.assertTrue(any("--engine llamacpp pin-status --complete --all-remotes" in line for line in lines))
            self.assertTrue(any("release-as=11474.0.0" in line for line in lines))
            self.assertEqual(head, _git(root, "rev-parse", "HEAD"))
            self.assertEqual(config, (root / "release-please-config.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
