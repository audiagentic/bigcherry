"""PA16: patch-rebase-check probing, quarantine fixed point, and the
apply --rebase-report --known-good staleness contract.

Real git fixtures throughout (same convention as
test_patch_source_isolation.py / test_re04_materialization_safety.py):
a synthetic upstream repo bumped from an "old" to a "new" revision, and a
synthetic ``engines/llamacpp/patches/`` root pointed to via ``paths.PATCHES``/
``paths.SRC_OVERLAY`` monkeypatching so the real repository's own patch set
is never touched by these tests.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bigcherry.core import paths  # noqa: E402
from bigcherry.patch import overlay  # noqa: E402
from bigcherry.patch import rebase  # noqa: E402

CLEAN_PATCH = """\
from bigcherry.patcher import Edit, FilePatch
GROUP = 'core'
STATE = 'validated'
PATCHES = [FilePatch(path='target.c', edits=(
    Edit(id='clean', anchor=r'^clean_anchor$', text='\\nclean_insert',
         guard=r'^clean_insert$', rationale='stable clean anchor'),
))]
"""

NOT_APPLICABLE_PATCH = """\
from bigcherry.patcher import Edit, FilePatch
GROUP = 'core'
STATE = 'validated'
PATCHES = [FilePatch(path='target.c', edits=(
    Edit(id='old-shape-only', anchor=r'^seed$', text='\\nold_only_insert',
         guard=r'^old_only_insert$', applies_if=r'^ONLY_OLD$',
         rationale='old shape only'),
))]
"""

FAILED_PATCH = """\
from bigcherry.patcher import Edit, FilePatch
GROUP = 'core'
STATE = 'validated'
PATCHES = [FilePatch(path='target.c', edits=(
    Edit(id='moved-anchor', anchor=r'^old_failure_anchor$', text='\\nfailed_insert',
         guard=r'^failed_insert$', rationale='anchor renamed by upstream'),
))]
"""

CONFLICT_A_PATCH = """\
from bigcherry.patcher import Edit, FilePatch
GROUP = 'alt'
STATE = 'untested'
CONFLICTS = ('0600_conflict_b',)
PATCHES = [FilePatch(path='target.c', edits=(
    Edit(id='conflict-a', anchor=r'^blocked_anchor$', text='\\nconflict_a_insert',
         guard=r'^conflict_a_insert$', rationale='alternative candidate A'),
))]
"""

CONFLICT_B_PATCH = """\
from bigcherry.patcher import Edit, FilePatch
GROUP = 'alt'
STATE = 'untested'
CONFLICTS = ('0500_conflict_a',)
PATCHES = [FilePatch(path='target.c', edits=(
    Edit(id='conflict-b', anchor=r'^blocked_anchor$', text='\\nconflict_b_insert',
         guard=r'^conflict_b_insert$', rationale='alternative candidate B'),
))]
"""

BLOCKED_PATCH = """\
from bigcherry.patcher import Edit, FilePatch
GROUP = 'core'
STATE = 'validated'
REQUIRES = ('0300_failed',)
PATCHES = [FilePatch(path='target.c', edits=(
    Edit(id='blocked', anchor=r'^blocked_anchor$', text='\\nblocked_insert',
         guard=r'^blocked_insert$'),
))]
"""


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _init_upstream(directory: Path) -> Path:
    repo = directory / "upstream"
    _git(directory, "init", str(repo))
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test")
    (repo / "target.c").write_text(
        "seed\nclean_anchor\nONLY_OLD\nold_failure_anchor\nblocked_anchor\n",
        encoding="utf-8",
    )
    _git(repo, "add", "target.c")
    _git(repo, "commit", "-m", "old")

    (repo / "target.c").write_text(
        "seed\nclean_anchor\nONLY_NEW\nrenamed_failure_anchor\nblocked_anchor\n",
        encoding="utf-8",
    )
    _git(repo, "add", "target.c")
    _git(repo, "commit", "-m", "new")
    return repo


class RebaseCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="bigcherry-rebase-test-")
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.upstream = _init_upstream(self.base)

        self.patches_root = self.base / "patches"
        self.patches_root.mkdir()
        (self.patches_root / "0100_clean.py").write_text(CLEAN_PATCH, encoding="utf-8")
        (self.patches_root / "0200_na.py").write_text(
            NOT_APPLICABLE_PATCH, encoding="utf-8"
        )
        (self.patches_root / "0300_failed.py").write_text(
            FAILED_PATCH, encoding="utf-8"
        )
        (self.patches_root / "0400_blocked.py").write_text(
            BLOCKED_PATCH, encoding="utf-8"
        )

        self.overlay_root = self.base / "overlay"
        self.overlay_root.mkdir()

        self._old_patches_root = paths.patches_root
        self._old_overlay = paths.SRC_OVERLAY
        paths.patches_root = lambda engine: self.patches_root
        paths.SRC_OVERLAY = self.overlay_root

    def tearDown(self) -> None:
        _git(self.upstream, "worktree", "prune")
        paths.patches_root = self._old_patches_root
        paths.SRC_OVERLAY = self._old_overlay

    def _patch_by_id(self, report: dict, patch_id: str) -> dict:
        return next(p for p in report["patches"] if p["patch_id"] == patch_id)

    def test_clean_not_applicable_failed_and_blocked_by_dependency(self):
        report = rebase.run_rebase_check("llamacpp", self.upstream, all_patches=True)

        self.assertEqual(
            self._patch_by_id(report, "0100_clean")["status"], rebase.STATUS_CLEAN
        )
        self.assertEqual(
            self._patch_by_id(report, "0200_na")["status"], rebase.STATUS_NOT_APPLICABLE
        )
        failed = self._patch_by_id(report, "0300_failed")
        self.assertEqual(failed["status"], rebase.STATUS_FAILED)
        edit = failed["files"][0]["edits"][0]
        self.assertEqual(edit["status"], rebase.EDIT_FAILED)
        self.assertEqual(edit["reason_code"], rebase.REASON_ANCHOR_NO_MATCH)
        self.assertEqual(edit["actual_matches"], 0)

        blocked = self._patch_by_id(report, "0400_blocked")
        self.assertEqual(blocked["status"], rebase.STATUS_BLOCKED)

        known_good = set(report["known_good_patch_ids"])
        self.assertEqual(known_good, {"0100_clean", "0200_na"})
        self.assertTrue(report["summary"]["reconciliation_required"])
        self.assertEqual(report["summary"]["failed"], 1)
        self.assertEqual(report["summary"]["blocked_by_dependency"], 1)

        # The vendor checkout itself must be untouched -- the probe runs in
        # an isolated detached worktree, never against `root` directly.
        status = _git(self.upstream, "status", "--porcelain")
        self.assertEqual(status, "")

    def test_render_report_reads_from_the_same_model_as_json(self):
        report = rebase.run_rebase_check("llamacpp", self.upstream, all_patches=True)
        table = rebase.render_report(report)
        self.assertIn("0300_failed", table)
        self.assertIn("FAILED_NEEDS_RECONCILIATION", table)
        self.assertIn("0400_blocked", table)
        self.assertIn("BLOCKED", table)
        self.assertIn("RECONCILIATION REQUIRED", table)

    def test_write_and_load_report_round_trip(self):
        report = rebase.run_rebase_check("llamacpp", self.upstream, all_patches=True)
        report_path = self.base / "report.json"
        rebase.write_report(report_path, report)
        loaded = rebase.load_report(report_path)
        self.assertEqual(loaded, report)


PROVIDER_PATCH = """\
from bigcherry.patcher import Edit, FilePatch
GROUP = 'core'
STATE = 'validated'
PATCHES = [FilePatch(path='target.c', edits=(
    Edit(id='implicit-provider', anchor=r'^seed$', text='\\nIMPLICIT_MARKER',
         guard=r'^IMPLICIT_MARKER$'),
    Edit(id='moved-anchor', anchor=r'^old_failure_anchor$', text='\\nfailed_insert',
         guard=r'^failed_insert$', rationale='anchor renamed by upstream'),
))]
"""

CONSUMER_PATCH = """\
from bigcherry.patcher import Edit, FilePatch
GROUP = 'core'
STATE = 'validated'
PATCHES = [FilePatch(path='target.c', edits=(
    Edit(id='implicit-consumer', anchor=r'^IMPLICIT_MARKER$', text='\\nconsumer_insert',
         guard=r'^consumer_insert$', rationale='intentionally undeclared dependency'),
))]
"""


class ConflictPartitionedAllPatchesTests(unittest.TestCase):
    """Found live on pin-bump's first real bump: `--all` used to hand every
    non-rejected patch to resolve_exact/quarantine_fixed_point as ONE joint
    composition, which crashes (uncaught ValueError) the instant the
    registry contains two intentional alternative candidates -- a real,
    permanent situation (this project's own registry has several)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="bigcherry-rebase-conflict-")
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.upstream = _init_upstream(self.base)

        self.patches_root = self.base / "patches"
        self.patches_root.mkdir()
        (self.patches_root / "0100_clean.py").write_text(CLEAN_PATCH, encoding="utf-8")
        (self.patches_root / "0500_conflict_a.py").write_text(
            CONFLICT_A_PATCH, encoding="utf-8"
        )
        (self.patches_root / "0600_conflict_b.py").write_text(
            CONFLICT_B_PATCH, encoding="utf-8"
        )

        self.overlay_root = self.base / "overlay"
        self.overlay_root.mkdir()

        self._old_patches_root = paths.patches_root
        self._old_overlay = paths.SRC_OVERLAY
        paths.patches_root = lambda engine: self.patches_root
        paths.SRC_OVERLAY = self.overlay_root

    def tearDown(self) -> None:
        _git(self.upstream, "worktree", "prune")
        paths.patches_root = self._old_patches_root
        paths.SRC_OVERLAY = self._old_overlay

    def test_all_patches_does_not_crash_on_conflicting_alternatives(self):
        report = rebase.run_rebase_check("llamacpp", self.upstream, all_patches=True)
        statuses = {p["patch_id"]: p["status"] for p in report["patches"]}
        self.assertEqual(statuses["0100_clean"], rebase.STATUS_CLEAN)
        self.assertEqual(statuses["0500_conflict_a"], rebase.STATUS_CLEAN)
        self.assertEqual(statuses["0600_conflict_b"], rebase.STATUS_CLEAN)
        self.assertEqual(report["summary"]["total"], 3)
        self.assertFalse(report["summary"]["reconciliation_required"])

    def test_partition_never_puts_conflicting_ids_in_the_same_group(self):
        modules = {m.patch_id: m for m in patchset_catalog()}
        ids = tuple(sorted(modules))
        groups = rebase._partition_conflict_free(ids, modules)
        for group in groups:
            for pid in group:
                self.assertTrue(
                    set(modules[pid].conflicts).isdisjoint(group),
                    f"{pid}'s conflicts leaked into its own group {group}",
                )


    def test_partition_respects_requires_closure_of_conflicts(self):
        # 1221-vs-1253 shape: A conflicts with B, C requires B. C must never
        # share A's group, or B is dragged in as context and resolution fails.
        from types import SimpleNamespace

        modules = {
            "a": SimpleNamespace(patch_id="a", conflicts=("b",), requires=()),
            "b": SimpleNamespace(patch_id="b", conflicts=("a",), requires=()),
            "c": SimpleNamespace(patch_id="c", conflicts=(), requires=("b",)),
        }
        groups = rebase._partition_conflict_free(("a", "b", "c"), modules)
        for group in groups:
            members = set(group)
            if "c" in members:
                self.assertNotIn("a", members)
        self.assertEqual(sorted(p for g in groups for p in g), ["a", "b", "c"])

def patchset_catalog():
    from bigcherry.patch import patchset

    return patchset.catalog("llamacpp", )


class QuarantineFixedPointTests(unittest.TestCase):
    """A patch that only worked because an earlier, now-broken patch's edit
    was silently present in the tree (no declared REQUIRES) must come out
    QUARANTINED, distinct from a direct anchor failure -- it only shows up
    once the pristine fixed-point reprobe removes the failed patch's
    contribution."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="bigcherry-rebase-quarantine-")
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.upstream = _init_upstream(self.base)

        self.patches_root = self.base / "patches"
        self.patches_root.mkdir()
        (self.patches_root / "0100_provider.py").write_text(
            PROVIDER_PATCH, encoding="utf-8"
        )
        (self.patches_root / "0200_consumer.py").write_text(
            CONSUMER_PATCH, encoding="utf-8"
        )

        self.overlay_root = self.base / "overlay"
        self.overlay_root.mkdir()

        self._old_patches_root = paths.patches_root
        self._old_overlay = paths.SRC_OVERLAY
        paths.patches_root = lambda engine: self.patches_root
        paths.SRC_OVERLAY = self.overlay_root

    def tearDown(self) -> None:
        _git(self.upstream, "worktree", "prune")
        paths.patches_root = self._old_patches_root
        paths.SRC_OVERLAY = self._old_overlay

    def test_undeclared_dependency_is_quarantined_not_failed(self):
        report = rebase.run_rebase_check("llamacpp", self.upstream, all_patches=True)
        by_id = {p["patch_id"]: p for p in report["patches"]}
        self.assertEqual(by_id["0100_provider"]["status"], rebase.STATUS_FAILED)
        self.assertEqual(by_id["0200_consumer"]["status"], rebase.STATUS_QUARANTINED)
        self.assertEqual(report["known_good_patch_ids"], [])
        self.assertEqual(report["summary"]["quarantined"], 1)
        self.assertEqual(report["summary"]["failed"], 1)


class StaleReportTests(unittest.TestCase):
    """Each bound identity field must independently trigger fail-closed
    rejection -- a report that outlives the state it describes must never
    silently authorize a known-good apply of the wrong subset."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="bigcherry-rebase-stale-")
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.upstream = _init_upstream(self.base)

        self.patches_root = self.base / "patches"
        self.patches_root.mkdir()
        (self.patches_root / "0100_clean.py").write_text(CLEAN_PATCH, encoding="utf-8")

        self.overlay_root = self.base / "overlay"
        self.overlay_root.mkdir()

        self._old_patches_root = paths.patches_root
        self._old_overlay = paths.SRC_OVERLAY
        paths.patches_root = lambda engine: self.patches_root
        paths.SRC_OVERLAY = self.overlay_root

        self.report = rebase.run_rebase_check("llamacpp", self.upstream, all_patches=True)

    def tearDown(self) -> None:
        _git(self.upstream, "worktree", "prune")
        paths.patches_root = self._old_patches_root
        paths.SRC_OVERLAY = self._old_overlay

    def test_fresh_report_passes(self):
        known_good = rebase._require_fresh("llamacpp", dict(self.report), self.upstream)
        self.assertEqual(set(known_good), {"0100_clean"})

    def test_schema_version_mismatch_is_stale(self):
        stale = dict(self.report, schema_version=self.report["schema_version"] + 1)
        with self.assertRaises(rebase.StaleRebaseReportError):
            rebase._require_fresh("llamacpp", stale, self.upstream)

    def test_semantics_version_mismatch_is_stale(self):
        stale = dict(
            self.report,
            patch_application_semantics_version=self.report[
                "patch_application_semantics_version"
            ]
            + 1,
        )
        with self.assertRaises(rebase.StaleRebaseReportError):
            rebase._require_fresh("llamacpp", stale, self.upstream)

    def test_upstream_revision_mismatch_is_stale(self):
        stale = dict(self.report, upstream_revision="0" * 40)
        with self.assertRaises(rebase.StaleRebaseReportError):
            rebase._require_fresh("llamacpp", stale, self.upstream)

    def test_bigcherry_revision_mismatch_is_stale(self):
        stale = dict(self.report, bigcherry_revision="0" * 40)
        with self.assertRaises(rebase.StaleRebaseReportError):
            rebase._require_fresh("llamacpp", stale, self.upstream)

    def test_post_apply_resume_checks_content_across_record_commits(self):
        report = dict(self.report, bigcherry_revision="0" * 40)
        rebase._require_fresh("llamacpp", report, self.upstream, already_applied=True)
        report["overlay_digest"] = "changed"
        with self.assertRaises(rebase.StaleRebaseReportError):
            rebase._require_fresh("llamacpp", report, self.upstream, already_applied=True)

    def test_overlay_digest_mismatch_is_stale(self):
        stale = dict(self.report, overlay_digest="deadbeef")
        with self.assertRaises(rebase.StaleRebaseReportError):
            rebase._require_fresh("llamacpp", stale, self.upstream)

    def test_patch_implementation_digest_mismatch_is_stale(self):
        patches = [dict(p) for p in self.report["patches"]]
        patches[0]["implementation_digest"] = "deadbeef"
        stale = dict(self.report, patches=patches)
        with self.assertRaises(rebase.StaleRebaseReportError):
            rebase._require_fresh("llamacpp", stale, self.upstream)

    def test_composition_tampered_selection_is_stale(self):
        # patches[] shrunk while the selector's patch_ids was left untouched --
        # digests for the remaining entries still match, so this must be
        # caught by the composition-consistency check, not a digest check.
        patches = [dict(p) for p in self.report["patches"]]
        stale = dict(self.report, patches=patches[:0])
        with self.assertRaises(rebase.StaleRebaseReportError):
            rebase._require_fresh("llamacpp", stale, self.upstream)

    def test_requires_drift_is_stale(self):
        # Simulates a packaged patch's patch.toml REQUIRES changing without
        # touching patch.py -- implementation_digest alone would miss this.
        patches = [dict(p) for p in self.report["patches"]]
        patches[0]["requires"] = ["some_other_patch"]
        stale = dict(self.report, patches=patches)
        with self.assertRaises(rebase.StaleRebaseReportError):
            rebase._require_fresh("llamacpp", stale, self.upstream)

    def test_conflicts_drift_is_stale(self):
        patches = [dict(p) for p in self.report["patches"]]
        patches[0]["conflicts"] = ["some_other_patch"]
        stale = dict(self.report, patches=patches)
        with self.assertRaises(rebase.StaleRebaseReportError):
            rebase._require_fresh("llamacpp", stale, self.upstream)

    def test_selector_widened_since_report_is_stale(self):
        # No patch bytes, overlay, or revision moved -- just the selector's
        # OWN resolution changed (e.g. an uncommitted config/recipes.toml
        # edit widening a recipe), which none of the digest/SHA checks would
        # otherwise notice.
        (self.patches_root / "0200_extra.py").write_text(CLEAN_PATCH, encoding="utf-8")
        with self.assertRaises(rebase.StaleRebaseReportError):
            rebase._require_fresh("llamacpp", dict(self.report), self.upstream)

    def _source_identity(self, *, patch_set_id: str, source_ref: str) -> object:
        from bigcherry.campaign import resolution as campaign_resolution

        return campaign_resolution.SelectorIdentity(engine="llamacpp", 
            selector_kind=campaign_resolution.SELECTOR_KIND_SOURCE,
            selector_name="bigcherry",
            source_name="bigcherry",
            source_ref=source_ref,
            patch_set_id=patch_set_id,
            patch_ids=("0100_clean",),
            module_hashes=(("0100_clean", "f" * 64),),
        )

    def test_source_report_binds_on_patch_set_id_not_just_patch_ids(self):
        # PA34 (supersedes the gpt-dev-agent ses_5307d9c58ec645cb finding):
        # two logically distinct compositions can resolve to the identical
        # module-id set -- the canonical SelectorIdentity, not a derived id
        # set, is what a source report binds on. Mocks _live_identity_for so
        # the binding logic is exercised in isolation, without needing the
        # real project's recipes.toml/catalog to agree with this fixture's
        # synthetic patches root.
        from unittest import mock

        source_report = dict(
            self.report,
            selector=self._source_identity(
                patch_set_id="psid-fresh",
                source_ref="deadbeef" * 5,
            ).to_payload(),
        )
        with mock.patch.object(
            rebase,
            "_live_identity_for",
            return_value=self._source_identity(
                patch_set_id="psid-fresh", source_ref="deadbeef" * 5
            ),
        ):
            # Fresh: the full identity agrees -- passes.
            rebase._require_fresh("llamacpp", dict(source_report), self.upstream)

        # Same resulting patch_ids, but a DIFFERENT live patch_set_id (the
        # exact case patch_set_id exists to catch) -- rejected even though
        # patch_ids alone look identical.
        with mock.patch.object(
            rebase,
            "_live_identity_for",
            return_value=self._source_identity(
                patch_set_id="psid-DIFFERENT", source_ref="deadbeef" * 5
            ),
        ):
            with self.assertRaises(rebase.StaleRebaseReportError):
                rebase._require_fresh("llamacpp", dict(source_report), self.upstream)

        # Same patch_set_id, but the source's ref moved (e.g. a pin bump) --
        # also rejected.
        with mock.patch.object(
            rebase,
            "_live_identity_for",
            return_value=self._source_identity(
                patch_set_id="psid-fresh", source_ref="cafef00d" * 5
            ),
        ):
            with self.assertRaises(rebase.StaleRebaseReportError):
                rebase._require_fresh("llamacpp", dict(source_report), self.upstream)

    def test_order_only_identity_drift_is_stale(self):
        # PA34: same id SET, different ORDER is a different identity -- the
        # pre-PA34 set-based comparison would have missed this.
        from unittest import mock
        from bigcherry.campaign import resolution as campaign_resolution

        (self.patches_root / "0200_second.py").write_text(CLEAN_PATCH, encoding="utf-8")
        self.report = rebase.run_rebase_check("llamacpp", self.upstream, all_patches=True)
        reported = campaign_resolution.SelectorIdentity.from_payload(
            self.report["selector"]
        )
        reordered = campaign_resolution.SelectorIdentity(engine="llamacpp", 
            selector_kind=reported.selector_kind,
            selector_name=reported.selector_name,
            source_name=reported.source_name,
            source_ref=reported.source_ref,
            patch_set_id=reported.patch_set_id,
            patch_ids=tuple(reversed(reported.patch_ids)),
            module_hashes=tuple(reversed(reported.module_hashes)),
        )
        with mock.patch.object(rebase, "_live_identity_for", return_value=reordered):
            with self.assertRaises(rebase.StaleRebaseReportError):
                rebase._require_fresh("llamacpp", dict(self.report), self.upstream)

    def test_hash_only_identity_drift_is_stale(self):
        # PA34: same ids and order, one module's content hash moved -- also
        # a different identity.
        from unittest import mock
        from bigcherry.campaign import resolution as campaign_resolution

        reported = campaign_resolution.SelectorIdentity.from_payload(
            self.report["selector"]
        )
        hashes = list(reported.module_hashes)
        hashes[0] = (hashes[0][0], "0" * 64)
        drifted = campaign_resolution.SelectorIdentity(engine="llamacpp", 
            selector_kind=reported.selector_kind,
            selector_name=reported.selector_name,
            source_name=reported.source_name,
            source_ref=reported.source_ref,
            patch_set_id=reported.patch_set_id,
            patch_ids=reported.patch_ids,
            module_hashes=tuple(hashes),
        )
        with mock.patch.object(rebase, "_live_identity_for", return_value=drifted):
            with self.assertRaises(rebase.StaleRebaseReportError):
                rebase._require_fresh("llamacpp", dict(self.report), self.upstream)

    def test_schema_1_selection_report_is_stale(self):
        # Schema 1 reports carried the ad-hoc `selection` block; under
        # schema 2 a report without the canonical selector payload is stale
        # on its own.
        v1 = dict(self.report, schema_version=1)
        del v1["selector"]
        v1["selection"] = {"patch_ids": ["0100_clean"], "all_patches": True}
        with self.assertRaises(rebase.StaleRebaseReportError):
            rebase._require_fresh("llamacpp", v1, self.upstream)

    def test_expected_selector_mismatch_rejects_a_fresh_report(self):
        # G2 (PA34): a FRESH report produced under a different selector is
        # not evidence for THIS selector, even when its module-id set
        # happens to match.
        from bigcherry.campaign import resolution as campaign_resolution

        actual = campaign_resolution.SelectorIdentity.from_payload(
            self.report["selector"]
        )
        other = campaign_resolution.SelectorIdentity(engine="llamacpp", 
            selector_kind=campaign_resolution.SELECTOR_KIND_SOURCE,
            selector_name="bigcherry",
            source_name="bigcherry",
            source_ref="deadbeef" * 5,
            patch_set_id="psid-other",
            patch_ids=actual.patch_ids,
            module_hashes=actual.module_hashes,
        )
        with self.assertRaises(rebase.StaleRebaseReportError):
            rebase.require_fresh_report("llamacpp", 
                dict(self.report),
                self.upstream,
                expected_selector=other,
            )
        # The matching expected selector passes.
        known_good = rebase.require_fresh_report("llamacpp", 
            dict(self.report),
            self.upstream,
            expected_selector=actual,
        )
        self.assertEqual(set(known_good), {"0100_clean"})

    def test_apply_known_good_rejects_stale_report(self):
        report_path = self.base / "report.json"
        stale = dict(self.report, upstream_revision="0" * 40)
        rebase.write_report(report_path, stale)
        with self.assertRaises(rebase.StaleRebaseReportError):
            rebase.apply_known_good("llamacpp", 
                self.upstream, report_path, force=True, dry_run=True
            )


class WriteOverlaySnapshotTests(unittest.TestCase):
    """Found live during the b10502->b10680 bump: a target left over from an
    older apply, with the same logical content but CRLF line endings, never
    got normalized to LF by a later apply -- the "already matches" check
    compared universal-newline-translated reads of both sides, which made a
    genuinely-CRLF target compare equal to the (always LF) incoming text."""

    def test_rewrites_a_target_that_only_differs_by_line_ending(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "overlay-file.cpp"
            target.write_bytes(b"line1\r\nline2\r\n")

            written = rebase._write_overlay_snapshot(
                root,
                {"overlay-file.cpp": "line1\nline2\n"},
                dry_run=False,
            )

            self.assertEqual(written, ["overlay-file.cpp"])
            self.assertEqual(target.read_bytes(), b"line1\nline2\n")

    def test_does_not_rewrite_a_target_already_byte_identical(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "overlay-file.cpp"
            target.write_bytes(b"line1\nline2\n")

            written = rebase._write_overlay_snapshot(
                root,
                {"overlay-file.cpp": "line1\nline2\n"},
                dry_run=False,
            )

            self.assertEqual(written, [])


class CopyOverlayTests(unittest.TestCase):
    """Same real bug, same fix, as WriteOverlaySnapshotTests -- but for
    the canonical ``patch.overlay.copy_overlay()`` plain-``apply`` path."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="bigcherry-copy-overlay-")
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.overlay_root = self.base / "overlay"
        self.overlay_root.mkdir()
        self.root = self.base / "root"
        self.root.mkdir()

    def test_rewrites_a_target_that_only_differs_by_line_ending(self):
        (self.overlay_root / "overlay-file.cpp").write_bytes(b"line1\nline2\n")
        target = self.root / "overlay-file.cpp"
        target.write_bytes(b"line1\r\nline2\r\n")

        written = overlay.copy_overlay(self.root, self.overlay_root, dry_run=False)

        self.assertEqual(written, ["overlay-file.cpp"])
        self.assertEqual(target.read_bytes(), b"line1\nline2\n")

    def test_does_not_rewrite_a_target_already_byte_identical(self):
        (self.overlay_root / "overlay-file.cpp").write_bytes(b"line1\nline2\n")
        target = self.root / "overlay-file.cpp"
        target.write_bytes(b"line1\nline2\n")

        written = overlay.copy_overlay(self.root, self.overlay_root, dry_run=False)

        self.assertEqual(written, [])

    def test_dry_run_captures_backup_and_simulated_overlay_bytes(self):
        (self.overlay_root / "overlay-file.cpp").write_bytes(b"new\n")
        target = self.root / "overlay-file.cpp"
        target.write_bytes(b"old\n")
        backup = {}
        simulated = {}

        written = overlay.copy_overlay(
            self.root,
            self.overlay_root,
            dry_run=True,
            backup=backup,
            sim_texts=simulated,
        )

        self.assertEqual(written, ["overlay-file.cpp"])
        self.assertEqual(backup, {"overlay-file.cpp": "old\n"})
        self.assertEqual(simulated, {"overlay-file.cpp": "new\n"})
        self.assertEqual(target.read_bytes(), b"old\n")

    def test_restore_overlay_restores_existing_and_removes_new_files(self):
        existing = self.root / "existing.cpp"
        existing.write_text("after\n", encoding="utf-8")
        new_file = self.root / "new.cpp"
        new_file.write_text("new\n", encoding="utf-8")

        overlay.restore_overlay(
            self.root,
            {"existing.cpp": "before\n", "new.cpp": None},
        )

        self.assertEqual(existing.read_text(encoding="utf-8"), "before\n")
        self.assertFalse(new_file.exists())


class ApplyKnownGoodTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="bigcherry-rebase-apply-")
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.upstream = _init_upstream(self.base)

        self.patches_root = self.base / "patches"
        self.patches_root.mkdir()
        (self.patches_root / "0100_clean.py").write_text(CLEAN_PATCH, encoding="utf-8")
        (self.patches_root / "0300_failed.py").write_text(
            FAILED_PATCH, encoding="utf-8"
        )

        self.overlay_root = self.base / "overlay"
        self.overlay_root.mkdir()

        self._old_patches_root = paths.patches_root
        self._old_overlay = paths.SRC_OVERLAY
        paths.patches_root = lambda engine: self.patches_root
        paths.SRC_OVERLAY = self.overlay_root

    def tearDown(self) -> None:
        _git(self.upstream, "worktree", "prune")
        paths.patches_root = self._old_patches_root
        paths.SRC_OVERLAY = self._old_overlay

    def _fake_record(self, *, stage: str = "audited"):
        """A real ReleaseRecord (so release/records.py's own stage-transition
        rules apply exactly as they would for a real apply), with .save()
        stubbed out so nothing touches the real releases/ directory."""
        from bigcherry.release import records as releases

        record = releases.ReleaseRecord(revision="deadbeef" * 5, stage=stage)
        record.audit = {"passed": True}
        record.save = lambda: None
        return record

    def test_apply_known_good_writes_only_the_known_good_subset(self):
        from unittest import mock

        report = rebase.run_rebase_check("llamacpp", self.upstream, all_patches=True)
        self.assertEqual(set(report["known_good_patch_ids"]), {"0100_clean"})
        report_path = self.base / "report.json"
        rebase.write_report(report_path, report)

        record = self._fake_record(stage="audited")
        with mock.patch.object(
            rebase.releases, "record_for_checkout", return_value=record
        ):
            result = rebase.apply_known_good("llamacpp", 
                self.upstream, report_path, force=False, dry_run=False
            )

        self.assertTrue(result.ok)
        self.assertTrue(result.partial)
        self.assertEqual(result.known_good_patch_ids, ("0100_clean",))
        content = (self.upstream / "target.c").read_text(encoding="utf-8")
        self.assertIn("clean_insert", content)
        # Partial reconciliation progress must NOT advance the release stage.
        self.assertEqual(record.stage, "audited")

    def test_apply_known_good_full_composition_advances_stage_to_patched(self):
        from unittest import mock

        (self.patches_root / "0300_failed.py").unlink()  # only the clean patch remains
        report = rebase.run_rebase_check("llamacpp", self.upstream, all_patches=True)
        self.assertEqual(set(report["known_good_patch_ids"]), {"0100_clean"})
        self.assertEqual(set(report["selector"]["patch_ids"]), {"0100_clean"})
        report_path = self.base / "report.json"
        rebase.write_report(report_path, report)

        record = self._fake_record(stage="audited")
        with mock.patch.object(
            rebase.releases, "record_for_checkout", return_value=record
        ):
            result = rebase.apply_known_good("llamacpp", 
                self.upstream, report_path, force=False, dry_run=False
            )

        self.assertTrue(result.ok)
        self.assertFalse(result.partial)
        self.assertEqual(record.stage, "patched")

    def test_partial_known_good_apply_refused_on_a_later_stage_tree(self):
        from unittest import mock

        report = rebase.run_rebase_check("llamacpp", self.upstream, all_patches=True)
        self.assertTrue(
            set(report["known_good_patch_ids"]) < set(report["selector"]["patch_ids"])
        )
        report_path = self.base / "report.json"
        rebase.write_report(report_path, report)

        record = self._fake_record(stage="generated")
        record.promotion = {"fake": "pointer"}
        record.manifest_hash = "fake-hash"
        with mock.patch.object(
            rebase.releases, "record_for_checkout", return_value=record
        ):
            with self.assertRaises(rebase.RebaseCheckError):
                rebase.apply_known_good("llamacpp", 
                    self.upstream, report_path, force=False, dry_run=False
                )
            # --force explicitly accepts invalidating later-stage evidence --
            # but it must actually invalidate it, not silently leave a
            # 'generated' tree's promotion/manifest pointing at a checkout
            # that was just replaced with an incomplete composition.
            result = rebase.apply_known_good("llamacpp", 
                self.upstream, report_path, force=True, dry_run=False
            )
        self.assertTrue(result.ok)
        self.assertTrue(result.partial)
        self.assertEqual(record.stage, "broken")
        self.assertIsNone(record.promotion)
        self.assertEqual(record.manifest_hash, "")


class SourceSelectorTests(unittest.TestCase):
    """--source: _selection_patch_ids' v2 selector, checked against the REAL
    project catalog/config -- must agree exactly with
    resolve_canonical_selection(), and the exactly-one-selector contract
    must hold between --source and --all."""

    def test_source_selector_matches_resolve_canonical_selection_exactly(self):
        from bigcherry.campaign import resolution as campaign_resolution
        from bigcherry.core import config as campaign_config
        from bigcherry.patch import patchset

        cfg = campaign_config.load(paths.RECIPES)
        catalog = patchset.catalog("llamacpp", )
        expected = campaign_resolution.resolve_canonical_selection("llamacpp", 
            "bigcherry", cfg, catalog
        )
        ids = rebase._selection_patch_ids("llamacpp", source_name="bigcherry", all_patches=False)
        self.assertEqual(set(ids), set(expected.patch_ids))

    def test_unknown_source_raises_rebase_check_error(self):
        with self.assertRaises(rebase.RebaseCheckError):
            rebase._selection_patch_ids("llamacpp", 
                source_name="not-a-real-source", all_patches=False
            )

    def test_no_selector_given_raises(self):
        with self.assertRaises(rebase.RebaseCheckError):
            rebase._selection_patch_ids("llamacpp", all_patches=False)

    def test_source_and_all_together_raises(self):
        with self.assertRaises(rebase.RebaseCheckError):
            rebase._selection_patch_ids("llamacpp", source_name="bigcherry", all_patches=True)


if __name__ == "__main__":
    unittest.main()


class UpstreamAbsorptionTests(unittest.TestCase):
    """A guard already matching the pristine upstream file is absorption."""

    def _probe(self, disk_text: str, texts: dict, edits, overlay_paths=frozenset()) -> str:
        from bigcherry.patch import rebase
        from bigcherry.patcher import FilePatch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "f.cpp").write_text(disk_text, encoding="utf-8")
            probe = rebase._probe_file_patch(
                FilePatch(path="f.cpp", edits=tuple(edits)), root, texts,
                context_lines=0, previous_revision=None, revision="r",
                overlay_paths=overlay_paths,
            )
            return rebase._classify_files([probe])

    def _edit(self, eid: str, old: str, new: str):
        from bigcherry.patcher import Edit
        return Edit(id=eid, anchor=re.escape(old), rationale="t", mode="replace",
                    text=new, guard=re.escape(new))

    def test_all_edits_already_upstream_is_absorbed(self):
        from bigcherry.patch import rebase
        status = self._probe("int b = 2;\n", {}, [self._edit("e", "int a = 1;", "int b = 2;")])
        self.assertEqual(status, rebase.STATUS_UPSTREAM_ABSORBED)

    def test_partial_upstream_absorption_needs_reconciliation(self):
        from bigcherry.patch import rebase
        status = self._probe(
            "int b = 2;\nint c = 3;\n", {},
            [self._edit("e1", "int a = 1;", "int b = 2;"), self._edit("e2", "int c = 3;", "int d = 4;")],
        )
        self.assertEqual(status, rebase.STATUS_FAILED)

    def test_guard_present_only_from_an_earlier_patch_is_not_absorbed(self):
        from bigcherry.patch import rebase
        status = self._probe(
            "int a = 1;\n", {"f.cpp": "int b = 2;\n"},
            [self._edit("e", "int a = 1;", "int b = 2;")],
        )
        self.assertEqual(status, rebase.STATUS_CLEAN_NOOP)

    def test_guard_only_match_upstream_needs_reconciliation(self):
        from bigcherry.patch import rebase
        from bigcherry.patcher import Edit
        edit = Edit(id="e", anchor=re.escape("int a = 1;"), rationale="t", mode="replace",
                    text="int b = 2; // ours", guard=re.escape("int b = 2;"))
        status = self._probe("int b = 2; // theirs\n", {}, [edit])
        self.assertEqual(status, rebase.STATUS_FAILED)

    def test_overlay_owned_file_is_never_attributed_to_upstream(self):
        from bigcherry.patch import rebase
        status = self._probe(
            "int b = 2;\n", {}, [self._edit("e", "int a = 1;", "int b = 2;")],
            overlay_paths=frozenset({"f.cpp"}),
        )
        self.assertEqual(status, rebase.STATUS_CLEAN_NOOP)
