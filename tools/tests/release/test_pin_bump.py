"""HI153: bigcherry pin-bump orchestrator tests.

The suite covers the composable phase functions plus a STOP/resume end-to-end
state-machine test against a real temporary git fixture. The E2E test mocks
external source/build work, but exercises the maintained ``run()`` entrypoint,
on-disk state, phase advancement, structured stop context, and resume path.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bigcherry.core.context import ProjectContext  # noqa: E402
from bigcherry.patch import disposition as patch_disposition  # noqa: E402
from bigcherry.release import pin_bump  # noqa: E402


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def _init_repo(root: Path) -> None:
    _git(root, "init")
    _git(root, "config", "user.email", "test@example.invalid")
    _git(root, "config", "user.name", "Test")
    (root / "file.txt").write_text("hello\n", encoding="utf-8")
    _git(root, "add", "file.txt")
    _git(root, "commit", "-m", "initial")


class PinBumpStateTests(unittest.TestCase):
    def test_round_trips_through_save_and_load(self):
        with tempfile.TemporaryDirectory() as directory:
            state_dir = Path(directory)
            state = pin_bump.PinBumpState(
                schema_version=1,
                run_id="run-1",
                from_ref="b10502",
                from_sha="a" * 40,
                to_ref="b10680",
                to_sha="b" * 40,
                transition_commit="c" * 40,
                tree_name="local",
                tree_path="/some/path",
                completed_phases=["preflight", "declare"],
                next_phase="pull",
            )
            state.save(state_dir)
            loaded = pin_bump.PinBumpState.load(state_dir)
            self.assertEqual(loaded, state)


class PinBumpStopResumeE2ETests(unittest.TestCase):
    """Exercise the real orchestrator state machine across a recoverable STOP."""

    def test_run_stops_after_coverage_and_resume_completes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "vendor"
            report_dir = Path(directory) / "report"
            dispositions = Path(directory) / "dispositions"
            root.mkdir(parents=True)
            dispositions.mkdir()
            _init_repo(root)

            class Record:
                stage = "pulled"
                audit = {}
                notes = ""
                revision = "a" * 40

                def slug(self):
                    return "b10680"

                def advance_to(self, stage):
                    self.stage = stage

                def save(self):
                    return None

            record = Record()
            clean_report = {"checks": [], "summary": {}, "patches": []}
            apply_calls = []

            def apply_once_then_resume(*args, **kwargs):
                apply_calls.append(1)
                if len(apply_calls) == 1:
                    raise pin_bump.PinBumpStop(
                        "apply",
                        "TEST_STOP",
                        "synthetic recoverable stop",
                    )
                return pin_bump.patch_rebase.ApplyKnownGoodResult(
                    ok=True,
                    selected_patch_ids=(),
                    known_good_patch_ids=(),
                    partial=False,
                )

            with (
                patch.object(
                    pin_bump, "acquire_maintenance_lock", return_value=nullcontext()
                ),
                patch.object(
                    pin_bump, "run_phase_preflight", return_value=("b10502", "b" * 40)
                ),
                patch.object(pin_bump, "run_phase_declare", return_value="c" * 40),
                patch.object(pin_bump, "_selector_patch_ids", return_value=("0100_x",)),
                patch.object(pin_bump, "_sync_campaign_mirror"),
                patch("bigcherry.cli.source.cmd_pull", return_value=0),
                patch("bigcherry.source.audit.audit", return_value=clean_report),
                patch("bigcherry.source.audit.passed", return_value=True),
                patch.object(
                    pin_bump.releases, "record_for_checkout", return_value=record
                ),
                patch.object(
                    pin_bump.patch_rebase, "run_rebase_check", return_value=clean_report
                ),
                patch.object(
                    pin_bump.patch_rebase,
                    "apply_known_good",
                    side_effect=apply_once_then_resume,
                ),
                patch.object(
                    pin_bump,
                    "classify_patch_coverage",
                    return_value={"complete": True, "outstanding": [], "composition_only_patch_ids": []},
                ),
                patch.object(pin_bump, "run_patch_tests", return_value=[]),
                patch.object(pin_bump, "_write_release_doc_best_effort"),
                patch.object(pin_bump, "_commit_release_records"),
                patch.object(
                    pin_bump, "run_phase_compile", return_value="compiled-tree-oid"
                ) as compile_phase,
                patch.object(pin_bump, "run_phase_cpu_smoke") as cpu_smoke_phase,
            ):
                with self.assertRaises(pin_bump.PinBumpStop) as stopped:
                    pin_bump.run(
                        cpu_smoke_build=None,
                        skip_cpu_smoke=True,
                        accept=False,
                        platform_name=None,
                        build_name=None,
                        engine="llamacpp",
                        target_ref="b10680",
                        root=root,
                        dispositions_dir=dispositions,
                        report_dir=report_dir,
                    )
                self.assertEqual(stopped.exception.code, "TEST_STOP")
                self.assertTrue((report_dir / "state.json").is_file())
                saved = pin_bump.PinBumpState.load(report_dir)
                self.assertEqual(saved.next_phase, "apply")
                self.assertIn("coverage", saved.completed_phases)

                result = pin_bump.run(
                    cpu_smoke_build=Path("cpu-build"),
                    skip_cpu_smoke=False,
                    accept=False,
                    platform_name="linux-radiance",
                    build_name=None,
                    engine="llamacpp",
                    target_ref="b10680",
                    root=root,
                    dispositions_dir=dispositions,
                    report_dir=report_dir,
                    resume=True,
                )

            self.assertTrue(result.ok)
            self.assertIn("complete", result.state.completed_phases)
            self.assertEqual(result.state.next_phase, "complete")
            self.assertEqual(len(apply_calls), 2)
            self.assertIn("compile", result.state.completed_phases)
            self.assertLess(
                result.state.completed_phases.index("apply"),
                result.state.completed_phases.index("compile"),
            )
            self.assertLess(
                result.state.completed_phases.index("compile"),
                result.state.completed_phases.index("reaudit"),
            )
            compile_phase.assert_called_once()
            self.assertEqual(compile_phase.call_args.kwargs["platform_name"], "linux-radiance")
            self.assertEqual(result.state.compile_platform, "linux-radiance")
            self.assertEqual(pin_bump.PinBumpState.load(report_dir).compile_platform, "linux-radiance")
            cpu_smoke_phase.assert_called_once()
            self.assertEqual(cpu_smoke_phase.call_args.kwargs["build_dir"], Path("cpu-build"))
            self.assertEqual(result.state.cpu_smoke_status, "passed")
            # the RAM-only smoke is the first runtime gate: after the source compile, before the final audit
            self.assertLess(
                result.state.completed_phases.index("compile"),
                result.state.completed_phases.index("cpu-smoke"),
            )
            self.assertLess(
                result.state.completed_phases.index("cpu-smoke"),
                result.state.completed_phases.index("reaudit"),
            )


class ResumePlatformTests(unittest.TestCase):
    def state(self, platform: str) -> pin_bump.PinBumpState:
        return pin_bump.PinBumpState(
            schema_version=3, run_id="r", from_ref="a", from_sha="", to_ref="b", to_sha="", transition_commit="",
            tree_name="local", tree_path="/t", compile_platform=platform)

    def test_platform_round_trips_through_save_and_load(self):
        with tempfile.TemporaryDirectory() as directory:
            self.state("linux-radiance").save(Path(directory))
            self.assertEqual(pin_bump.PinBumpState.load(Path(directory)).compile_platform, "linux-radiance")

    def test_resume_reuses_the_saved_platform_and_refuses_a_different_one(self):
        saved = self.state("linux-radiance")
        self.assertEqual(pin_bump._resume_platform(saved, platform_name=None), "linux-radiance")
        self.assertEqual(pin_bump._resume_platform(saved, platform_name="linux-radiance"), "linux-radiance")
        self.assertEqual(pin_bump._resume_platform(self.state(""), platform_name="p"), "p")
        self.assertIsNone(pin_bump._resume_platform(self.state(""), platform_name=None))
        with self.assertRaises(pin_bump.PinBumpStop) as stopped:
            pin_bump._resume_platform(saved, platform_name="other")
        self.assertEqual((stopped.exception.phase, stopped.exception.code), ("resume", "RESUME_PLATFORM_MISMATCH"))


class SchemaThreeRoundTripTests(unittest.TestCase):
    def test_selector_fields_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            state_dir = Path(directory)
            state = pin_bump.PinBumpState(
                schema_version=3,
                run_id="run-1",
                from_ref="b10502",
                from_sha="a" * 40,
                to_ref="b10680",
                to_sha="b" * 40,
                transition_commit="c" * 40,
                tree_name="local",
                tree_path="/some/path",
                completed_phases=["preflight", "declare"],
                next_phase="pull",
                selector_kind="source",
                selector_name="bigcherry",
                selector_patch_ids=("0100_x", "0200_y"),
                coverage_report_sha256="deadbeef",
            )
            state.save(state_dir)
            loaded = pin_bump.PinBumpState.load(state_dir)
            self.assertEqual(loaded, state)
            # PA34 (dev-gpt-agent req_41a3133e657340c7 Q3): the persisted
            # membership freeze is NOT the canonical selector identity --
            # it persists under its own key and never as "selector".
            on_disk = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
            self.assertEqual(on_disk["schema_version"], 3)
            self.assertIn("selection_freeze", on_disk)
            self.assertNotIn("selector", on_disk)

    def test_legacy_schema_two_state_migrates_on_load(self):
        # A real in-flight schema-2 state.json (pre-PA34) carries the old
        # "selector" key. load() must read it AND migrate to schema 3 in
        # memory, so the next save persists "selection_freeze" (never both).
        with tempfile.TemporaryDirectory() as directory:
            state_dir = Path(directory)
            (state_dir / "state.json").write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "run_id": "run-legacy",
                        "target": {
                            "from_ref": "b10502",
                            "from_sha": "a" * 40,
                            "to_ref": "b10680",
                            "to_sha": "b" * 40,
                        },
                        "transition_commit": "c" * 40,
                        "tree": {"name": "local", "path": "/some/path"},
                        "resume": {
                            "completed_phases": ["preflight"],
                            "next_phase": "declare",
                        },
                        "selector": {
                            "kind": "source",
                            "name": "bigcherry",
                            "patch_ids": ["0100_x"],
                        },
                        "coverage_report_sha256": "deadbeef",
                    }
                ),
                encoding="utf-8",
            )
            loaded = pin_bump.PinBumpState.load(state_dir)
            self.assertEqual(loaded.schema_version, 3)
            self.assertEqual(loaded.selector_kind, "source")
            self.assertEqual(loaded.selector_name, "bigcherry")
            self.assertEqual(loaded.selector_patch_ids, ("0100_x",))
            loaded.save(state_dir)
            on_disk = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
            self.assertEqual(on_disk["schema_version"], 3)
            self.assertEqual(
                on_disk["selection_freeze"],
                {"kind": "source", "name": "bigcherry", "patch_ids": ["0100_x"]},
            )
            self.assertNotIn("selector", on_disk)

    def test_schema_one_state_loads_with_empty_selector_not_a_crash(self):
        # A real schema-1 state.json on disk (written before this plan)
        # has no "selector" key at all -- load() must not KeyError.
        with tempfile.TemporaryDirectory() as directory:
            state_dir = Path(directory)
            state = pin_bump.PinBumpState(
                schema_version=1,
                run_id="run-1",
                from_ref="b10502",
                from_sha="a" * 40,
                to_ref="b10680",
                to_sha="b" * 40,
                transition_commit="c" * 40,
                tree_name="local",
                tree_path="/some/path",
                completed_phases=["preflight"],
                next_phase="declare",
            )
            state.save(state_dir)
            loaded = pin_bump.PinBumpState.load(state_dir)
            self.assertEqual(loaded.selector_kind, "")
            self.assertEqual(loaded.selector_patch_ids, ())

    def _schema_two_payload(self, **selector_override):
        payload = {
            "schema_version": 2,
            "run_id": "run-legacy",
            "target": {
                "from_ref": "b10502",
                "from_sha": "a" * 40,
                "to_ref": "b10680",
                "to_sha": "b" * 40,
            },
            "transition_commit": "c" * 40,
            "tree": {"name": "local", "path": "/some/path"},
            "resume": {"completed_phases": ["preflight"], "next_phase": "declare"},
            "coverage_report_sha256": "deadbeef",
        }
        if "selector" in selector_override:
            payload["selector"] = selector_override["selector"]
        return payload

    def test_schema_two_missing_selector_key_fails_closed(self):
        # PA34 Q3 (dev-gpt-agent req_1d02cb052310446c): promoting a
        # schema-2 state to schema 3 before checking its "selector" shape
        # would let a state with no selector binding at all slip past the
        # schema<2 legacy-unbound guard as an already-schema-3 state.
        with tempfile.TemporaryDirectory() as directory:
            state_dir = Path(directory)
            (state_dir / "state.json").write_text(
                json.dumps(self._schema_two_payload()), encoding="utf-8"
            )
            with self.assertRaises(pin_bump.PinBumpStop) as ctx:
                pin_bump.PinBumpState.load(state_dir)
            self.assertEqual(ctx.exception.code, "LEGACY_STATE_SELECTOR_UNBOUND")

    def test_schema_two_malformed_selector_shape_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            state_dir = Path(directory)
            (state_dir / "state.json").write_text(
                json.dumps(
                    self._schema_two_payload(selector={"kind": "source"})
                ),
                encoding="utf-8",
            )
            with self.assertRaises(pin_bump.PinBumpStop) as ctx:
                pin_bump.PinBumpState.load(state_dir)
            self.assertEqual(ctx.exception.code, "LEGACY_STATE_SELECTOR_UNBOUND")

    def test_schema_two_non_source_kind_fails_closed(self):
        # dev-gpt-agent round-3 (req_ab94edd31aa04419 Q3): schema-2 state
        # only ever represented SOURCE selectors -- a malformed/foreign
        # kind like "experiment" must not be promoted, since
        # _selector_patch_ids() ignores selector_kind entirely and always
        # resolves selector_name as a source.
        with tempfile.TemporaryDirectory() as directory:
            state_dir = Path(directory)
            (state_dir / "state.json").write_text(
                json.dumps(
                    self._schema_two_payload(
                        selector={
                            "kind": "experiment",
                            "name": "bigcherry",
                            "patch_ids": ["0100_x"],
                        }
                    )
                ),
                encoding="utf-8",
            )
            with self.assertRaises(pin_bump.PinBumpStop) as ctx:
                pin_bump.PinBumpState.load(state_dir)
            self.assertEqual(ctx.exception.code, "LEGACY_STATE_SELECTOR_UNBOUND")

    def test_schema_two_non_string_patch_ids_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            state_dir = Path(directory)
            (state_dir / "state.json").write_text(
                json.dumps(
                    self._schema_two_payload(
                        selector={
                            "kind": "source",
                            "name": "bigcherry",
                            "patch_ids": [1, 2],
                        }
                    )
                ),
                encoding="utf-8",
            )
            with self.assertRaises(pin_bump.PinBumpStop) as ctx:
                pin_bump.PinBumpState.load(state_dir)
            self.assertEqual(ctx.exception.code, "LEGACY_STATE_SELECTOR_UNBOUND")


class ValidateResumeTests(unittest.TestCase):
    """Resume-time identity checks: a --resume with a different
    target/tree, or an in-flight run whose state predates selector
    binding, must fail closed, not silently continue."""

    def _state(self, **overrides) -> pin_bump.PinBumpState:
        base = dict(
            schema_version=2,
            run_id="run-1",
            from_ref="b10502",
            from_sha="a" * 40,
            to_ref="b10680",
            to_sha="b" * 40,
            transition_commit="c" * 40,
            tree_name="local",
            tree_path=str(Path("/some/path")),
            completed_phases=["preflight"],
            next_phase="declare",
            selector_kind="source",
            selector_name="bigcherry",
            selector_patch_ids=("0100_x",),
        )
        base.update(overrides)
        return pin_bump.PinBumpState(**base)

    def test_schema_one_resume_fails_closed(self):
        state = self._state(schema_version=1)
        with self.assertRaises(pin_bump.PinBumpStop) as ctx:
            pin_bump._validate_resume(
                state,
                target_ref="b10680",
                vendor_root=Path("/some/path"),
            )
        self.assertEqual(ctx.exception.code, "LEGACY_STATE_SELECTOR_UNBOUND")

    def test_target_mismatch_fails_closed(self):
        state = self._state()
        with self.assertRaises(pin_bump.PinBumpStop) as ctx:
            pin_bump._validate_resume(
                state,
                target_ref="b99999",
                vendor_root=Path("/some/path"),
            )
        self.assertEqual(ctx.exception.code, "RESUME_TARGET_MISMATCH")

    def test_tree_mismatch_fails_closed(self):
        state = self._state()
        with self.assertRaises(pin_bump.PinBumpStop) as ctx:
            pin_bump._validate_resume(
                state,
                target_ref="b10680",
                vendor_root=Path("/different/path"),
            )
        self.assertEqual(ctx.exception.code, "RESUME_TREE_MISMATCH")

    def test_matching_target_and_tree_passes(self):
        state = self._state()
        pin_bump._validate_resume(
            state,
            target_ref="b10680",
            vendor_root=Path("/some/path"),
        )  # no raise


class ResumeSelectorTests(unittest.TestCase):
    def _state(self, **overrides) -> pin_bump.PinBumpState:
        base = dict(
            schema_version=2,
            run_id="run-1",
            from_ref="b10502",
            from_sha="a" * 40,
            to_ref="b10680",
            to_sha="b" * 40,
            transition_commit="c" * 40,
            tree_name="local",
            tree_path="/some/path",
            completed_phases=["preflight"],
            next_phase="declare",
            selector_kind="source",
            selector_name="bigcherry",
            selector_patch_ids=("0100_x",),
        )
        base.update(overrides)
        return pin_bump.PinBumpState(**base)

    def test_no_cli_selector_reuses_persisted_selector(self):
        state = self._state()
        kind, name = pin_bump._resume_selector(state, source_name=None)
        self.assertEqual((kind, name), ("source", "bigcherry"))

    def test_matching_cli_source_is_accepted(self):
        state = self._state()
        kind, name = pin_bump._resume_selector(state, source_name="bigcherry")
        self.assertEqual((kind, name), ("source", "bigcherry"))

    def test_mismatched_cli_source_name_fails_closed(self):
        state = self._state()
        with self.assertRaises(pin_bump.PinBumpStop) as ctx:
            pin_bump._resume_selector(state, source_name="release")
        self.assertEqual(ctx.exception.code, "RESUME_SELECTOR_MISMATCH")


class RequireSelectorMembershipUnchangedTests(unittest.TestCase):
    def test_unchanged_membership_passes(self):
        state = pin_bump.PinBumpState(
            schema_version=2,
            run_id="r",
            from_ref="a",
            from_sha="a" * 40,
            to_ref="b",
            to_sha="b" * 40,
            transition_commit="c" * 40,
            tree_name="local",
            tree_path="/p",
            completed_phases=[],
            next_phase="coverage",
            selector_kind="source",
            selector_name="bigcherry-serving-base",
            selector_patch_ids=tuple(
                sorted(
                    pin_bump.patch_rebase._selection_patch_ids(
                        "llamacpp",
                        source_name="bigcherry-serving-base",
                        all_patches=False,
                    )
                )
            ),
        )
        pin_bump._require_selector_membership_unchanged(
            state,
            engine="llamacpp",
            selector_kind="source",
            selector_name="bigcherry-serving-base",
        )  # no raise -- real catalog, unchanged since state was built above

    def test_drifted_membership_fails_closed(self):
        state = pin_bump.PinBumpState(
            schema_version=2,
            run_id="r",
            from_ref="a",
            from_sha="a" * 40,
            to_ref="b",
            to_sha="b" * 40,
            transition_commit="c" * 40,
            tree_name="local",
            tree_path="/p",
            completed_phases=[],
            next_phase="coverage",
            selector_kind="source",
            selector_name="bigcherry-serving-base",
            selector_patch_ids=("this_patch_id_does_not_exist_anymore",),
        )
        with self.assertRaises(pin_bump.PinBumpStop) as ctx:
            pin_bump._require_selector_membership_unchanged(
                state,
                engine="llamacpp",
                selector_kind="source",
                selector_name="bigcherry-serving-base",
            )
        self.assertEqual(ctx.exception.code, "RESUME_SELECTION_CHANGED")


class FailureEnvelopeTests(unittest.TestCase):
    def test_envelope_has_the_documented_shape(self):
        exc = pin_bump.PinBumpStop(
            "coverage",
            "PATCH_QUARANTINED",
            "patch_b became invalid",
            evidence={"patch_id": "patch_b", "status": "QUARANTINED"},
            recommended_actions=["reconcile", "rerun with --resume"],
        )
        envelope = pin_bump.failure_envelope(
            "run-1",
            {"from_ref": "b10502", "to_ref": "b10680"},
            "c" * 40,
            {"name": "local", "path": "/x"},
            exc,
        )
        self.assertEqual(envelope["schema_version"], 1)
        self.assertEqual(envelope["operation"], "pin-bump")
        self.assertEqual(envelope["status"], "STOPPED")
        self.assertEqual(envelope["phase"], "coverage")
        self.assertEqual(envelope["failure"]["code"], "PATCH_QUARANTINED")
        self.assertTrue(envelope["failure"]["human_required"])
        self.assertEqual(envelope["failure"]["evidence"]["patch_id"], "patch_b")
        self.assertEqual(
            envelope["failure"]["recommended_actions"],
            ["reconcile", "rerun with --resume"],
        )


class PreviousCompositionCleanupTests(unittest.TestCase):
    def test_only_files_the_composition_created_are_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _init_repo(root)
            (root / "tracked.h").write_text("upstream\n")
            subprocess.run(["git", "-C", str(root), "add", "tracked.h"], check=True)
            for name in ("overlay.h", "created.h", "unrelated.txt"):
                (root / name).write_text("x\n")
            created = [
                ("p1", SimpleNamespace(create=True, path="created.h")),
                ("p1", SimpleNamespace(create=False, path="tracked.h")),
            ]
            with (
                patch.object(pin_bump.patch_rebase, "_overlay_texts",
                             return_value={"overlay.h": "x", "tracked.h": "x"}),
                patch.object(pin_bump, "_selected_file_patches", return_value=created),
            ):
                pin_bump._remove_previous_composition_before_pull("radiance", root, ("p1",))
            self.assertEqual(
                sorted(f.name for f in root.iterdir() if f.is_file()), ["file.txt", "tracked.h", "unrelated.txt"])

    def test_an_unresolvable_selection_stops_the_pull(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _init_repo(root)
            (root / "left.h").write_text("x\n")
            with (
                patch.object(pin_bump.patch_rebase, "_overlay_texts", return_value={}),
                patch.object(pin_bump, "_selected_file_patches", side_effect=ValueError("unknown patch")),
            ):
                with self.assertRaises(pin_bump.PinBumpStop) as caught:
                    pin_bump._remove_previous_composition_before_pull("radiance", root, ("gone",))
            self.assertIn("unknown patch", str(caught.exception))
            self.assertTrue((root / "left.h").exists())


class OverlaySelfHealTests(unittest.TestCase):
    def test_not_safe_when_other_checks_also_failed(self):
        report = {
            "checks": [
                {"id": "overlay.vendor_sync", "ok": False, "actual": ["a.cpp"]},
                {"id": "mmq.types", "ok": False},
            ]
        }
        safe, drifted = pin_bump.check_overlay_self_heal(report)
        self.assertFalse(safe)
        self.assertEqual(drifted, [])

    def test_safe_when_overlay_vendor_sync_is_the_only_failure(self):
        report = {
            "checks": [
                {"id": "overlay.vendor_sync", "ok": False, "actual": ["a.cpp", "b.cu"]},
                {"id": "mmq.types", "ok": True},
            ]
        }
        safe, drifted = pin_bump.check_overlay_self_heal(report)
        self.assertTrue(safe)
        self.assertEqual(drifted, ["a.cpp", "b.cu"])

    def test_run_phases_uses_canonical_overlay_owner_for_newline_self_heal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vendor_root = root / "vendor"
            report_dir = root / "report"
            vendor_root.mkdir()
            record = type(
                "Record",
                (),
                {
                    "stage": "audited",
                    "audit": {},
                    "notes": "",
                    "save": lambda self: None,
                },
            )()
            state = pin_bump.PinBumpState(
                schema_version=2,
                run_id="run-1",
                from_ref="b1",
                from_sha="a" * 40,
                to_ref="b2",
                to_sha="b" * 40,
                transition_commit="c" * 40,
                tree_name="local",
                tree_path=str(vendor_root),
                completed_phases=["preflight", "declare", "pull"],
                next_phase="audit",
                selector_kind="source",
                selector_name="bigcherry",
                selector_patch_ids=(),
            )
            failed_report = {
                "checks": [{"id": "overlay.vendor_sync", "ok": False}],
                "summary": {},
            }
            clean_report = {"checks": [], "summary": {}}

            with (
                patch.object(pin_bump, "_adopt_selection_change", return_value=False),
                patch.object(
                    pin_bump, "acquire_maintenance_lock", return_value=nullcontext()
                ),
                patch(
                    "bigcherry.source.audit.audit",
                    side_effect=[failed_report, clean_report],
                ),
                patch("bigcherry.source.audit.passed", side_effect=[False, True, True]),
                patch.object(
                    pin_bump, "check_overlay_self_heal", return_value=(True, ["a.cpp"])
                ),
                patch.object(
                    pin_bump.patch_overlay, "copy_overlay", return_value=[]
                ) as copy_overlay,
                patch.object(
                    pin_bump.releases, "record_for_checkout", return_value=record
                ),
                patch(
                    "bigcherry.patch.catalog.cross_check",
                    return_value=["stop after self-heal"],
                ),
            ):
                with self.assertRaises(pin_bump.PinBumpStop) as stopped:
                    pin_bump._run_phases(
                        cpu_smoke_build=None,
                        skip_cpu_smoke=True,
                        accept=False,
                        platform_name=None,
                        build_name=None,
                        state=state,
                        engine="llamacpp",
                        target_ref="b2",
                        selector_kind="source",
                        selector_name="bigcherry",
                        repo_root=root,
                        vendor_root=vendor_root,
                        dispositions_dir=root / "dispositions",
                        report_dir=report_dir,
                    )

            self.assertEqual(stopped.exception.code, "PATCH_LINT_FAILED")
            copy_overlay.assert_called_once_with(
                vendor_root, ProjectContext.resolve(engine="llamacpp").overlay_root, dry_run=False
            )


class SyncCampaignMirrorTests(unittest.TestCase):
    """An existing mirror must be usable before the bump can leave pull."""

    def test_never_raises_when_no_mirror_exists(self):
        from unittest import mock
        from bigcherry.core.context import ProjectContext

        with (
            tempfile.TemporaryDirectory() as work,
            tempfile.TemporaryDirectory() as project,
        ):
            fake_context = ProjectContext(engine="llamacpp", 
                project_root=Path(project),
                config_path=Path(project) / "config" / "recipes.toml",
                artifacts_root=Path(project) / "artifacts",
                work_root=Path(work),
                upstream_repo=Path(work)
                / "upstream"
                / "llama.cpp.git",  # never created
                overlay_root=Path(project) / "engines" / "llamacpp" / "overlay",
                patches_root=Path(project) / "engines" / "llamacpp" / "patches",
            )
            with mock.patch.object(
                ProjectContext, "resolve", return_value=fake_context
            ):
                pin_bump._sync_campaign_mirror(
                    engine="llamacpp", target_ref="b99999", revision="a" * 40
                )
                # must not raise -- that is the entire test

    def test_stops_at_pull_on_a_broken_mirror(self):
        from unittest import mock
        from bigcherry.core.context import ProjectContext

        with (
            tempfile.TemporaryDirectory() as work,
            tempfile.TemporaryDirectory() as project,
        ):
            mirror = Path(work) / "upstream" / "llama.cpp.git"
            mirror.mkdir(parents=True)
            (mirror / "HEAD").write_text("not a real git dir\n", encoding="utf-8")
            fake_context = ProjectContext(engine="llamacpp", 
                project_root=Path(project),
                config_path=Path(project) / "config" / "recipes.toml",
                artifacts_root=Path(project) / "artifacts",
                work_root=Path(work),
                upstream_repo=mirror,
                overlay_root=Path(project) / "engines" / "llamacpp" / "overlay",
                patches_root=Path(project) / "engines" / "llamacpp" / "patches",
            )
            with mock.patch.object(
                ProjectContext, "resolve", return_value=fake_context
            ):
                with self.assertRaises(pin_bump.PinBumpStop) as caught:
                    pin_bump._sync_campaign_mirror(
                        engine="llamacpp", target_ref="b99999", revision="a" * 40
                    )
                self.assertEqual(caught.exception.phase, "pull")
                self.assertEqual(caught.exception.code, "MIRROR_SYNC_FAILED")


class WriteReleaseDocBestEffortTests(unittest.TestCase):
    """The release doc is a documentation convenience (real patch-doc
    template), not a bump-correctness requirement -- must never raise even
    when the recipe/vendor tree can't be resolved."""

    def test_never_raises_on_a_bogus_recipe(self):
        pin_bump._write_release_doc_best_effort(
            engine="llamacpp",
            repo_root=Path("H:/development/projects/bigcherry"),
            vendor_root=Path("does-not-exist"),
            selector_kind="source",
            selector_name="not-a-real-recipe-name",
            target_ref="b99999",
        )  # must not raise -- that is the entire test


class RequireCoverageReportTests(unittest.TestCase):
    """gpt-dev-agent review of c236acc (P1, session ses_5307d9c58ec645cb):
    the coverage-report digest gate must be unconditional and run every
    time apply is about to happen, not only on --resume."""

    def _state(self, **overrides) -> pin_bump.PinBumpState:
        base = dict(
            schema_version=2,
            run_id="r",
            from_ref="a",
            from_sha="a" * 40,
            to_ref="b",
            to_sha="b" * 40,
            transition_commit="c" * 40,
            tree_name="local",
            tree_path="/p",
            completed_phases=[],
            next_phase="apply",
            selector_kind="source",
            selector_name="bigcherry",
            selector_patch_ids=("0100_x",),
            coverage_report_sha256="",
        )
        base.update(overrides)
        return pin_bump.PinBumpState(**base)

    def test_unbound_digest_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "rebase-recipe.json"
            report_path.write_text("{}", encoding="utf-8")
            state = self._state(coverage_report_sha256="")
            with self.assertRaises(pin_bump.PinBumpStop) as ctx:
                pin_bump._require_coverage_report(state, report_path)
            self.assertEqual(ctx.exception.code, "COVERAGE_REPORT_UNBOUND")

    def test_missing_report_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "rebase-recipe.json"  # never written
            state = self._state(coverage_report_sha256="deadbeef")
            with self.assertRaises(pin_bump.PinBumpStop) as ctx:
                pin_bump._require_coverage_report(state, report_path)
            self.assertEqual(ctx.exception.code, "COVERAGE_REPORT_MISSING")

    def test_modified_report_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "rebase-recipe.json"
            report_path.write_text('{"a": 1}', encoding="utf-8")
            recorded = pin_bump._sha256_file(report_path)
            report_path.write_text('{"a": 2}', encoding="utf-8")  # modified after
            state = self._state(coverage_report_sha256=recorded)
            with self.assertRaises(pin_bump.PinBumpStop) as ctx:
                pin_bump._require_coverage_report(state, report_path)
            self.assertEqual(ctx.exception.code, "COVERAGE_REPORT_MODIFIED")

    def test_matching_digest_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "rebase-recipe.json"
            report_path.write_text('{"a": 1}', encoding="utf-8")
            recorded = pin_bump._sha256_file(report_path)
            state = self._state(coverage_report_sha256=recorded)
            pin_bump._require_coverage_report(state, report_path)  # no raise


class LoadStateOrStopTests(unittest.TestCase):
    """gpt-dev-agent review (session ses_5307d9c58ec645cb, second pass on
    e0a5b34): PinBumpState.load() itself can raise JSONDecodeError/KeyError/
    OSError on a corrupt state.json, violating pin_bump's own "PinBumpStop,
    never a bare exception" contract. _load_state_or_stop() closes that."""

    def test_malformed_json_fails_closed_with_structured_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            state_dir = Path(directory)
            (state_dir / "state.json").write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(pin_bump.PinBumpStop) as ctx:
                pin_bump._load_state_or_stop(state_dir)
            self.assertEqual(ctx.exception.code, "RESUME_STATE_INVALID")

    def test_missing_required_field_fails_closed_with_structured_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            state_dir = Path(directory)
            (state_dir / "state.json").write_text(
                '{"schema_version": 2}',
                encoding="utf-8",  # missing run_id, target, etc.
            )
            with self.assertRaises(pin_bump.PinBumpStop) as ctx:
                pin_bump._load_state_or_stop(state_dir)
            self.assertEqual(ctx.exception.code, "RESUME_STATE_INVALID")

    def test_valid_state_loads_normally(self):
        with tempfile.TemporaryDirectory() as directory:
            state_dir = Path(directory)
            state = pin_bump.PinBumpState(
                schema_version=3,
                run_id="r",
                from_ref="a",
                from_sha="a" * 40,
                to_ref="b",
                to_sha="b" * 40,
                transition_commit="c" * 40,
                tree_name="local",
                tree_path="/p",
                completed_phases=[],
                next_phase="declare",
                selector_kind="source",
                selector_name="bigcherry",
                selector_patch_ids=("0100_x",),
            )
            state.save(state_dir)
            loaded = pin_bump._load_state_or_stop(state_dir)
            self.assertEqual(loaded, state)


class RequireCoverageReportIOErrorTests(unittest.TestCase):
    """gpt-dev-agent review (second pass on e0a5b34): _sha256_file() can
    raise OSError/FileNotFoundError if the report becomes unreadable or
    disappears between the is_file() check and the read -- must become a
    structured PinBumpStop, not a bare exception."""

    def _state(self, **overrides) -> pin_bump.PinBumpState:
        base = dict(
            schema_version=2,
            run_id="r",
            from_ref="a",
            from_sha="a" * 40,
            to_ref="b",
            to_sha="b" * 40,
            transition_commit="c" * 40,
            tree_name="local",
            tree_path="/p",
            completed_phases=[],
            next_phase="apply",
            selector_kind="source",
            selector_name="bigcherry",
            selector_patch_ids=("0100_x",),
            coverage_report_sha256="deadbeef",
        )
        base.update(overrides)
        return pin_bump.PinBumpState(**base)

    def test_disappearing_report_between_check_and_read_fails_closed(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "rebase-recipe.json"
            report_path.write_text("{}", encoding="utf-8")
            state = self._state()
            with mock.patch.object(
                pin_bump,
                "_sha256_file",
                side_effect=FileNotFoundError("gone"),
            ):
                with self.assertRaises(pin_bump.PinBumpStop) as ctx:
                    pin_bump._require_coverage_report(state, report_path)
            self.assertEqual(ctx.exception.code, "COVERAGE_REPORT_MISSING")

    def test_unreadable_report_fails_closed(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "rebase-recipe.json"
            report_path.write_text("{}", encoding="utf-8")
            state = self._state()
            with mock.patch.object(
                pin_bump,
                "_sha256_file",
                side_effect=PermissionError("denied"),
            ):
                with self.assertRaises(pin_bump.PinBumpStop) as ctx:
                    pin_bump._require_coverage_report(state, report_path)
            self.assertEqual(ctx.exception.code, "COVERAGE_REPORT_UNREADABLE")


class ContextRecoveryNeverMasksOriginalStopTests(unittest.TestCase):
    """gpt-dev-agent review (second pass): the except block's best-effort
    disk re-read (when `state` is None) must never itself raise and
    replace the original PinBumpStop with an unrelated one."""

    def test_corrupt_state_on_disk_during_context_recovery_does_not_mask_original(self):
        with tempfile.TemporaryDirectory() as directory:
            report_dir = Path(directory) / "resume-b99999"
            report_dir.mkdir(parents=True)
            # A state.json exists but is corrupt -- run() never gets far
            # enough to bind `state` locally (RESUME_STATE_MISSING path
            # isn't hit since the file DOES exist; _load_state_or_stop
            # itself raises RESUME_STATE_INVALID, and `state` stays None
            # per its unconditional pre-try initialization).
            (report_dir / "state.json").write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(pin_bump.PinBumpStop) as ctx:
                pin_bump.run(cpu_smoke_build=None, skip_cpu_smoke=True, accept=False, platform_name=None, build_name=None, engine="llamacpp", target_ref="b99999", resume=True, report_dir=report_dir)
            # The ORIGINAL failure must survive -- not get replaced by a
            # second failure from the except block's own disk re-read.
            self.assertEqual(ctx.exception.code, "RESUME_STATE_INVALID")


class RunResumeStateMissingTests(unittest.TestCase):
    """gpt-dev-agent review of c236acc (P1): --resume must never silently
    reinterpret a missing state.json as "start a fresh run"."""

    def test_resume_with_no_state_file_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            report_dir = Path(directory) / "resume-b99999"  # never created
            with self.assertRaises(pin_bump.PinBumpStop) as ctx:
                pin_bump.run(
                    cpu_smoke_build=None,
                    skip_cpu_smoke=True,
                    accept=False,
                    platform_name=None,
                    build_name=None,
                    engine="llamacpp",
                    target_ref="b99999",
                    resume=True,
                    report_dir=report_dir,
                )
            self.assertEqual(ctx.exception.code, "RESUME_STATE_MISSING")
            # gpt-dev-agent review P2: even this early failure must carry
            # real context, not fall through as "unresolved" -- here there
            # genuinely is no state yet, so run_id=="unresolved" IS correct;
            # this asserts the placeholder path itself still populates all
            # three fields rather than leaving any unset/None.
            self.assertEqual(ctx.exception.run_id, "unresolved")
            self.assertEqual(
                ctx.exception.target, {"from_ref": "?", "to_ref": "b99999"}
            )
            self.assertIsNotNone(ctx.exception.tree)

    def test_resume_with_mismatched_target_retains_loaded_state_context(self):
        # gpt-dev-agent review P2: a PinBumpStop raised by resume
        # VALIDATION (state WAS loaded) must attach that state's real
        # run_id/target/tree -- not the "unresolved" placeholder -- since
        # moving _validate_resume() inside run()'s try is what this test
        # actually exercises.
        with tempfile.TemporaryDirectory() as directory:
            report_dir = Path(directory) / "resume-b10680"
            state = pin_bump.PinBumpState(
                schema_version=3,
                run_id="real-run-id",
                from_ref="b10502",
                from_sha="a" * 40,
                to_ref="b10680",
                to_sha="b" * 40,
                transition_commit="c" * 40,
                tree_name="local",
                tree_path=str(Path("/some/path")),
                completed_phases=["preflight"],
                next_phase="declare",
                selector_kind="source",
                selector_name="bigcherry",
                selector_patch_ids=("0100_x",),
            )
            state.save(report_dir)
            with self.assertRaises(pin_bump.PinBumpStop) as ctx:
                pin_bump.run(
                    cpu_smoke_build=None,
                    skip_cpu_smoke=True,
                    accept=False,
                    platform_name=None,
                    build_name=None,
                    engine="llamacpp",
                    target_ref="b99999-WRONG",  # deliberate mismatch
                    resume=True,
                    report_dir=report_dir,
                    root=Path("/some/path"),
                )
            self.assertEqual(ctx.exception.code, "RESUME_TARGET_MISMATCH")
            self.assertEqual(ctx.exception.run_id, "real-run-id")
            self.assertEqual(
                ctx.exception.target, {"from_ref": "b10502", "to_ref": "b10680"}
            )


class WriteReleaseDocReportBindingTests(unittest.TestCase):
    """gpt-dev-agent review of c236acc (P1): with report_dir supplied, a
    missing/invalid report must skip the doc, never silently fall back to
    a fresh (TOCTOU-prone) selector resolution."""

    def test_missing_report_skips_doc_without_fresh_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            report_dir = Path(directory)  # no rebase-recipe.json in it
            from unittest import mock

            with mock.patch(
                "bigcherry.patch.rebase._selection_patch_ids",
            ) as fresh_resolve:
                pin_bump._write_release_doc_best_effort(
                    engine="llamacpp",
                    repo_root=Path("H:/development/projects/bigcherry"),
                    vendor_root=Path("does-not-exist"),
                    selector_kind="source",
                    selector_name="bigcherry",
                    target_ref="b99999",
                    report_dir=report_dir,
                )  # must not raise
            fresh_resolve.assert_not_called()


class CheaperBumpRoundTests(unittest.TestCase):
    """RUM59: one round reports every failing check, and a fix resumes without hand work."""

    def test_compile_phase_reports_every_check_that_fails(self):
        def cannot_run():
            raise pin_bump.BumpCheckError("not built")

        def check(name, code, run):
            return SimpleNamespace(id=name, failure_code=code, tools=(), patch_attributed=False, run=run)

        checks = (check("syntax", "COMPOSITION_COMPILE_FAILED", lambda: ["a"]),
                  check("abi", "PLUGIN_ABI_MISMATCH", cannot_run),
                  check("tests", "COMPONENT_TEST_FAILED", lambda: ["b"]))
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "rebase-recipe.json"
            report.write_text(json.dumps({"selector": {"patch_ids": []}}), encoding="utf-8")
            with (patch.object(pin_bump, "adapter", return_value=SimpleNamespace(compile_checks=lambda *a, **k: checks)),
                  patch.object(pin_bump.ProjectContext, "resolve", return_value=None)):
                with self.assertRaises(pin_bump.PinBumpStop) as stopped:
                    pin_bump.run_phase_compile(engine="radiance", vendor_root=Path(directory), workdir=Path(directory),
                                               recipe_report_path=report, target_ref="v2", platform_name=None)
        self.assertEqual(stopped.exception.code, "COMPOSITION_COMPILE_FAILED")
        self.assertEqual([f["check"] for f in stopped.exception.evidence["also_failed"]], ["tests"])
        self.assertEqual(stopped.exception.evidence["not_run"], ["abi"])

    def test_failed_lane_attempts_do_not_collide_on_the_same_commit(self):
        state = SimpleNamespace(run_id="f" * 32)
        self.assertNotEqual(pin_bump._lane_run_id(state), pin_bump._lane_run_id(state))

    def test_a_stop_commits_the_runs_release_records(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _init_repo(root)
            (root / "releases").mkdir()
            (root / "releases" / "v2.json").write_text("{}\n", encoding="utf-8")
            (root / "releases" / "index.json").write_text("[]\n", encoding="utf-8")
            with self.assertRaises(pin_bump.PinBumpStop):
                with pin_bump._records_committed_on_stop(root, "v2"):
                    raise pin_bump.PinBumpStop("compile", "X", "stop")
            pin_bump.require_clean_controller_checkout(root)

    def test_resume_takes_a_changed_patch_list_and_goes_back_to_the_pull(self):
        state = SimpleNamespace(selector_patch_ids=("0100_x",), completed_phases=["preflight", "declare", "pull", "apply"])
        with (patch.object(pin_bump, "_selector_patch_ids", return_value=("0100_x", "0200_y")),
              patch.object(pin_bump, "require_clean_controller_checkout") as clean,
              patch.object(pin_bump, "_remove_bigcherry_untracked_source"),
              patch("bigcherry.patch.catalog.load_catalog", return_value={"0100_x": None})):
            self.assertTrue(pin_bump._adopt_selection_change(
                state, repo_root=Path("."), engine="radiance", vendor_root=Path("."),
                selector_kind="source", selector_name="radiance"))
        clean.assert_called_once()
        self.assertEqual(state.selector_patch_ids, ("0100_x", "0200_y"))
        self.assertEqual((state.next_phase, state.completed_phases), ("pull", ["preflight", "declare"]))


class CommitReleaseRecordsTests(unittest.TestCase):
    """gpt-dev-agent review, 2026-08-31: a successful bump used to leave its
    own releases/<tag>.json etc uncommitted, blocking the very next
    mandatory step (build+smoke, which refuses a dirty controller tree).
    _commit_release_records() closes that gap -- narrowly, by exact
    pathspec, never touching pin-transition.json or anything else."""

    def test_noop_when_nothing_owned_exists(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _init_repo(root)
            head_before = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            pin_bump._commit_release_records(
                repo_root=root, target_ref="b99999"
            )  # must not raise
            head_after = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            self.assertEqual(head_before, head_after)  # no commit made

    def test_untagged_commit_pin_commits_the_12_hex_record(self):
        # A commit pin's record is named by records.release_key: the 12-hex prefix, not the full sha.
        sha = "451b136874084650992668bed9e8662deb58de88"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _init_repo(root)
            (root / "releases").mkdir()
            (root / "releases" / f"{sha[:12]}.json").write_text('{"x": 1}\n', encoding="utf-8")
            (root / "releases" / "index.json").write_text("[]\n", encoding="utf-8")
            pin_bump._commit_release_records(repo_root=root, target_ref=sha)
            status = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                                    check=True, capture_output=True, text=True).stdout
            self.assertEqual(status.strip(), "")

    def test_commits_only_owned_paths_not_an_unrelated_dirty_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _init_repo(root)
            (root / "releases").mkdir()
            (root / "releases" / "b99999.json").write_text(
                '{"x": 1}\n', encoding="utf-8"
            )
            (root / "releases" / "index.json").write_text("[]\n", encoding="utf-8")
            (root / "releases" / "b99999-patches.md").write_text(
                "# doc\n", encoding="utf-8"
            )
            # Simulate a concurrent, unrelated uncommitted change on this
            # shared working tree -- must survive untouched and unstaged.
            (root / "unrelated.txt").write_text(
                "someone else's work\n", encoding="utf-8"
            )

            pin_bump._commit_release_records(repo_root=root, target_ref="b99999")

            status = subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            self.assertIn("?? unrelated.txt", status)
            self.assertNotIn(
                "releases", status
            )  # the owned paths are now committed, not staged

            log = subprocess.run(
                ["git", "-C", str(root), "show", "--stat", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            self.assertIn("b99999.json", log)
            self.assertIn("index.json", log)
            self.assertIn("b99999-patches.md", log)
            self.assertNotIn("unrelated.txt", log)

    def test_idempotent_on_a_second_call(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _init_repo(root)
            (root / "releases").mkdir()
            (root / "releases" / "b99999.json").write_text(
                '{"x": 1}\n', encoding="utf-8"
            )
            (root / "releases" / "index.json").write_text("[]\n", encoding="utf-8")

            pin_bump._commit_release_records(repo_root=root, target_ref="b99999")
            head_after_first = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()

            pin_bump._commit_release_records(
                repo_root=root, target_ref="b99999"
            )  # must not raise
            head_after_second = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            self.assertEqual(
                head_after_first, head_after_second
            )  # no empty second commit

    def test_never_touches_pin_transition_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _init_repo(root)
            (root / "releases").mkdir()
            (root / "releases" / "b99999.json").write_text(
                '{"x": 1}\n', encoding="utf-8"
            )
            (root / "releases" / "index.json").write_text("[]\n", encoding="utf-8")
            (root / "releases" / "pin-transition.json").write_text(
                '{"tag": "b99999"}\n', encoding="utf-8"
            )

            pin_bump._commit_release_records(repo_root=root, target_ref="b99999")

            status = subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            self.assertIn(
                "pin-transition.json", status
            )  # still uncommitted -- untouched


class AcquireMaintenanceLockTests(unittest.TestCase):
    """Found live on pin-bump's first real invocation: acquire_maintenance_lock()
    used to call .acquire() itself AND get used as `with acquire_maintenance_lock(...)`,
    whose __enter__ also calls .acquire() -- a double-acquire in one process
    that tripped its own "already held" check before any real work happened."""

    def test_returned_lock_is_not_pre_acquired(self):
        from bigcherry.core.context import ProjectContext
        from unittest import mock

        with (
            tempfile.TemporaryDirectory() as work,
            tempfile.TemporaryDirectory() as project,
        ):
            fake_context = ProjectContext(engine="llamacpp", 
                project_root=Path(project),
                config_path=Path(project) / "config" / "recipes.toml",
                artifacts_root=Path(project) / "artifacts",
                work_root=Path(work),
                upstream_repo=Path(work) / "upstream",
                overlay_root=Path(project) / "engines" / "llamacpp" / "overlay",
                patches_root=Path(project) / "engines" / "llamacpp" / "patches",
            )
            with mock.patch.object(
                ProjectContext, "resolve", return_value=fake_context
            ):
                lock = pin_bump.acquire_maintenance_lock(Path(project), "llamacpp")
                self.assertFalse(lock.path.is_dir())
                with lock:  # must not raise -- __enter__ does the one real acquire
                    self.assertTrue(lock.path.is_dir())
                self.assertFalse(lock.path.is_dir())


class RequireCleanControllerCheckoutTests(unittest.TestCase):
    def test_passes_on_a_clean_repo(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _init_repo(root)
            pin_bump.require_clean_controller_checkout(root)  # must not raise

    def test_stops_on_a_dirty_repo(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _init_repo(root)
            (root / "file.txt").write_text("changed\n", encoding="utf-8")
            with self.assertRaises(pin_bump.PinBumpStop) as ctx:
                pin_bump.require_clean_controller_checkout(root)
            self.assertEqual(ctx.exception.code, "CONTROLLER_DIRTY")
            self.assertEqual(ctx.exception.phase, "preflight")


def _entry(patch_id, status, *, failed=()):
    return {
        "patch_id": patch_id,
        "status": status,
        "implementation_digest": "d1",
        "requires": (),
        "files": [
            {
                "path": "ggml/src/x.cpp",
                "edits": [{"edit_id": "ok-edit", "status": "applied-clean"}]
                + [
                    {"edit_id": edit_id, "status": "failed", "reason_code": "anchor-no-match",
                     "actual_matches": 0, "expect_matches": 1}
                    for edit_id in failed
                ],
            }
        ],
    }


class PinBumpProductionLintTests(unittest.TestCase):
    def test_diagnostic_kind_failure_blocks_before_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = pin_bump.PinBumpState(
                schema_version=3, run_id="lint", from_ref="old",
                from_sha="a" * 40, to_ref="new", to_sha="b" * 40,
                transition_commit="c" * 40, tree_name="local", tree_path=str(root),
                completed_phases=["preflight", "declare", "pull", "drift", "audit"],
                next_phase="patch-lint",
            )
            problem = "source radiance (production): rad0000_example kind diagnostic not allowed"
            with (
                patch.object(pin_bump, "acquire_maintenance_lock", return_value=nullcontext()),
                patch.object(pin_bump, "_adopt_selection_change", return_value=False),
                patch("bigcherry.patch.catalog.cross_check", return_value=[]) as catalog,
                patch("bigcherry.patch.source_policy.repository_source_problems",
                      return_value=(problem,)) as source_gate,
                patch.object(pin_bump.patch_rebase, "run_rebase_check") as probe,
            ):
                with self.assertRaises(pin_bump.PinBumpStop) as stopped:
                    pin_bump._run_phases(
                        state=state, engine="radiance", target_ref="new",
                        selector_kind="source", selector_name="radiance",
                        repo_root=root, vendor_root=root, dispositions_dir=root,
                        report_dir=root, cpu_smoke_build=None, skip_cpu_smoke=True,
                        accept=False, platform_name=None, build_name=None,
                    )
            self.assertEqual((stopped.exception.phase, stopped.exception.code),
                             ("patch-lint", "PATCH_LINT_FAILED"))
            self.assertEqual(stopped.exception.evidence["problems"], [problem])
            catalog.assert_called_once_with("radiance", verify_validation_evidence=False)
            source_gate.assert_called_once_with("radiance")
            probe.assert_not_called()


class CoverageProbeOrderTests(unittest.TestCase):
    def _exercise(self, selected_status):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report_dir = root / "report"
            report_dir.mkdir()
            dispositions = root / "dispositions"
            dispositions.mkdir()
            state = pin_bump.PinBumpState(
                schema_version=3, run_id="probe", from_ref="old",
                from_sha="a" * 40, to_ref="new", to_sha="b" * 40,
                transition_commit="c" * 40, tree_name="local", tree_path=str(root),
                completed_phases=["preflight", "declare", "pull", "drift", "audit", "patch-lint"],
                next_phase="coverage", selector_kind="source",
                selector_name="bigcherry", selector_patch_ids=("0300_x",),
            )
            selected = {"patches": [_entry(
                "0300_x", selected_status,
                failed=("anchor",) if selected_status != "CLEAN" else (),
            )]}
            all_report = {"patches": [
                _entry("0300_x", "CLEAN"),
                _entry("0400_y", "FAILED_NEEDS_RECONCILIATION", failed=("advisory",)),
            ]}
            calls = []

            def probe(*args, **kwargs):
                calls.append("focal" if kwargs.get("focal_overlay_patch_id") else ("all" if kwargs.get("all_patches") else "selected"))
                return all_report if kwargs.get("all_patches") else selected

            with (
                patch.object(pin_bump, "acquire_maintenance_lock", return_value=nullcontext()),
                patch.object(pin_bump, "_adopt_selection_change", return_value=False),
                patch.object(pin_bump, "_require_selector_membership_unchanged"),
                patch.object(pin_bump.patch_rebase, "run_rebase_check", side_effect=probe),
                patch("bigcherry.patch.catalog.load_catalog", return_value={
                    "0300_x": SimpleNamespace(state="validated"),
                    "0400_y": SimpleNamespace(state="untested"),
                }),
                patch.object(pin_bump, "run_patch_tests", return_value=[]),
                patch.object(pin_bump.patch_rebase, "apply_known_good",
                             side_effect=pin_bump.PinBumpStop("apply", "TEST_DONE", "stop after coverage")),
            ):
                with self.assertRaises(pin_bump.PinBumpStop) as stopped:
                    pin_bump._run_phases(
                        state=state, engine="llamacpp", target_ref="new",
                        selector_kind="source", selector_name="bigcherry",
                        repo_root=root, vendor_root=root,
                        dispositions_dir=dispositions, report_dir=report_dir,
                        cpu_smoke_build=None, skip_cpu_smoke=True, accept=False,
                        platform_name=None, build_name=None,
                    )
            artifacts = {
                name: json.loads((report_dir / name).read_text())
                for name in ("coverage.json", "patch-failures.json", "rebase-recipe.json")
                if (report_dir / name).exists()
            }
            return calls, stopped.exception, state, artifacts

    def test_selected_failure_skips_all_patches_probe_and_retains_failure_evidence(self):
        calls, stopped, state, artifacts = self._exercise("FAILED_NEEDS_RECONCILIATION")
        self.assertEqual(calls, ["selected"])
        self.assertEqual((stopped.phase, stopped.code), ("coverage", "RECIPE_PATCHES_FAILED"))
        self.assertEqual(stopped.evidence["patch_failures"][0]["failed_edits"][0]["edit_id"], "anchor")
        self.assertEqual(state.next_phase, "coverage")
        self.assertEqual(artifacts, {})

    def test_selected_success_runs_all_probe_and_preserves_advisory_artifacts(self):
        calls, stopped, state, artifacts = self._exercise("CLEAN")
        self.assertEqual(calls, ["selected", "all", "focal"])
        self.assertEqual(stopped.code, "TEST_DONE")
        self.assertEqual(state.next_phase, "apply")
        self.assertTrue(state.coverage_report_sha256)
        self.assertEqual(artifacts["coverage.json"]["outstanding"][0]["patch_id"], "0400_y")
        self.assertEqual(artifacts["coverage.json"]["outstanding"][0]["probe"], "all-patches")
        self.assertEqual(artifacts["patch-failures.json"]["patches"],
                         artifacts["coverage.json"]["outstanding"])
        self.assertEqual(artifacts["rebase-recipe.json"]["patches"][0]["patch_id"], "0300_x")


class RecipeFailureStopTests(unittest.TestCase):
    def test_clean_recipe_does_not_stop(self):
        pin_bump.stop_on_recipe_failures(
            phase="coverage", recipe_report={"patches": [_entry("0300_x", "CLEAN")]}
        )

    def test_every_failing_recipe_patch_is_listed_with_its_failed_edits(self):
        report = {
            "patches": [
                _entry("0300_x", "CLEAN"),
                _entry("0400_y", "FAILED_NEEDS_RECONCILIATION", failed=("e1", "e2")),
                _entry("0500_z", "BLOCKED_BY_DEPENDENCY"),
            ]
        }
        with self.assertRaises(pin_bump.PinBumpStop) as ctx:
            pin_bump.stop_on_recipe_failures(phase="coverage", recipe_report=report)
        self.assertEqual(ctx.exception.code, "RECIPE_PATCHES_FAILED")
        failures = ctx.exception.evidence["patch_failures"]
        self.assertEqual([f["patch_id"] for f in failures], ["0400_y", "0500_z"])
        self.assertEqual([e["edit_id"] for e in failures[0]["failed_edits"]], ["e1", "e2"])
        self.assertEqual(failures[0]["failed_edits"][0]["reason_code"], "anchor-no-match")


class CoverageClassificationTests(unittest.TestCase):
    def _classify(self, directory, *, all_patches, recipe=(), focal=None, states=None):
        return pin_bump.classify_patch_coverage(
            all_report={"patches": list(all_patches)},
            recipe_report={"patches": list(recipe)},
            catalog_states=states or {e["patch_id"]: "untested" for e in all_patches},
            dispositions_dir=Path(directory),
            focal_probe=focal or (lambda patch_id: None),
        )

    def test_real_failure_outside_the_build_is_outstanding_and_does_not_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            coverage = self._classify(
                directory, all_patches=[_entry("1206_x", "FAILED_NEEDS_RECONCILIATION", failed=("e1",))]
            )
        self.assertFalse(coverage["complete"])
        self.assertEqual(coverage["composition_only_patch_ids"], [])
        (failure,) = coverage["outstanding"]
        self.assertEqual((failure["patch_id"], failure["probe"]), ("1206_x", "all-patches"))
        self.assertEqual([e["edit_id"] for e in failure["failed_edits"]], ["e1"])

    def test_patch_clean_over_the_build_is_composition_only(self):
        with tempfile.TemporaryDirectory() as directory:
            coverage = self._classify(
                directory,
                all_patches=[_entry("1206_x", "FAILED_NEEDS_RECONCILIATION", failed=("e1",))],
                focal=lambda patch_id: _entry(patch_id, "CLEAN"),
            )
        self.assertTrue(coverage["complete"])
        self.assertEqual(coverage["composition_only_patch_ids"], ["1206_x"])
        self.assertEqual(coverage["outstanding"], [])

    def test_focal_failure_reports_the_focal_edits(self):
        with tempfile.TemporaryDirectory() as directory:
            coverage = self._classify(
                directory,
                all_patches=[_entry("1206_x", "FAILED_NEEDS_RECONCILIATION", failed=("collision",))],
                focal=lambda patch_id: _entry(patch_id, "FAILED_NEEDS_RECONCILIATION", failed=("real",)),
            )
        (failure,) = coverage["outstanding"]
        self.assertEqual(failure["probe"], "focal-overlay")
        self.assertEqual([e["edit_id"] for e in failure["failed_edits"]], ["real"])

    def test_recipe_report_is_the_authority_for_recipe_patches(self):
        probed = []
        with tempfile.TemporaryDirectory() as directory:
            coverage = self._classify(
                directory,
                all_patches=[_entry("1294_x", "FAILED_NEEDS_RECONCILIATION", failed=("collision",))],
                recipe=[_entry("1294_x", "CLEAN")],
                focal=lambda patch_id: probed.append(patch_id),
            )
        self.assertTrue(coverage["complete"])
        self.assertEqual(probed, [])

    def test_upstream_absorbed_is_outstanding_without_a_focal_probe(self):
        probed = []
        with tempfile.TemporaryDirectory() as directory:
            coverage = self._classify(
                directory,
                all_patches=[_entry("1206_x", "UPSTREAM_ABSORBED")],
                focal=lambda patch_id: probed.append(patch_id),
            )
        self.assertEqual(probed, [])
        self.assertEqual(coverage["outstanding"][0]["status"], "UPSTREAM_ABSORBED")

    def test_a_disposition_covers_a_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            patch_disposition.save_disposition(
                Path(directory),
                patch_disposition.Disposition(
                    patch_id="1206_x",
                    disposition="known_broken",
                    failure_status="FAILED_NEEDS_RECONCILIATION",
                    reason="upstream removed anchor",
                    owner="rd",
                    tracking_item="RD13",
                ),
            )
            coverage = self._classify(
                directory, all_patches=[_entry("1206_x", "FAILED_NEEDS_RECONCILIATION", failed=("e1",))]
            )
        self.assertTrue(coverage["complete"])




class SourceCompilePhaseTests(unittest.TestCase):
    def _state(self, **overrides) -> pin_bump.PinBumpState:
        base = dict(
            schema_version=3,
            run_id="run-compile",
            from_ref="b11474",
            from_sha="a" * 40,
            to_ref="b11552",
            to_sha="b" * 40,
            transition_commit="c" * 40,
            tree_name="local",
            tree_path="/vendor",
            completed_phases=[
                "preflight",
                "declare",
                "pull",
                "audit",
                "patch-lint",
                "coverage",
                "apply",
                "compile",
            ],
            next_phase="reaudit",
            selector_kind="source",
            selector_name="bigcherry",
            selector_patch_ids=("0100_demo",),
            coverage_report_sha256="report-sha",
            compile_tree_oid="tree-oid",
            compile_status="passed",
        )
        base.update(overrides)
        return pin_bump.PinBumpState(**base)

    def test_compile_failure_envelope_names_patch_and_upstream_line(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = root / "rebase-recipe.json"
            report.write_text(
                json.dumps({"selector": {"patch_ids": ["0100_demo"]}}),
                encoding="utf-8",
            )
            ownership = {
                "ggml/src/ggml-cuda/demo.cu": [
                    None,
                    pin_bump.SourceLineOwner("0100_demo", "insert-helper"),
                    None,
                    None,
                ]
            }
            failures = [
                "ggml/src/ggml-cuda/demo.cu:2: error: wrong argument count\n"
                "candidate expects 6 arguments",
                "ggml/src/ggml-cuda/demo.cu:4: error: no matching function\n"
                "candidate declaration is here",
            ]
            with (
                patch.object(pin_bump.shutil, "which", return_value="/usr/bin/clang++"),
                patch.object(
                    pin_bump.source_compile_check,
                    "check_cuda_contracts",
                    return_value=failures,
                ),
                patch.object(
                    pin_bump,
                    "_build_patch_line_ownership",
                    return_value=ownership,
                ),
            ):
                with self.assertRaises(pin_bump.PinBumpStop) as stopped:
                    pin_bump.run_phase_compile(
                        engine="llamacpp",
                        vendor_root=root,
                        workdir=root / "work",
                        recipe_report_path=report,
                        target_ref="b11552",
                        platform_name=None,
                    )

            envelope = pin_bump.failure_envelope(
                "run-compile",
                {"from_ref": "b11474", "to_ref": "b11552"},
                "c" * 40,
                {"name": "local", "path": str(root)},
                stopped.exception,
            )
            self.assertEqual(
                envelope["failure"]["code"], "SOURCE_COMPILE_FAILED"
            )
            errors = envelope["failure"]["evidence"]["errors"]
            patched = next(item for item in errors if item["line"] == 2)
            upstream = next(item for item in errors if item["line"] == 4)
            self.assertEqual(patched["owner"], "0100_demo")
            self.assertEqual(patched["edit_id"], "insert-helper")
            self.assertIn("wrong argument count", patched["message"][0])
            self.assertEqual(upstream["owner"], "upstream")
            self.assertEqual(upstream["related_patches"], ["0100_demo"])
            self.assertTrue(
                any(
                    "owning patch" in action
                    for action in envelope["failure"]["recommended_actions"]
                )
            )
            self.assertTrue(
                any(
                    "--resume" in action
                    for action in envelope["failure"]["recommended_actions"]
                )
            )

    def test_compile_unavailable_stops_with_install_hint(self):
        with patch.object(pin_bump.shutil, "which", return_value=None):
            with self.assertRaises(pin_bump.PinBumpStop) as stopped:
                pin_bump.run_phase_compile(
                    engine="llamacpp",
                    vendor_root=Path("/vendor"),
                    workdir=Path("/work"),
                    recipe_report_path=Path("/report"),
                    target_ref="b11552",
                    platform_name=None,
                )
        self.assertEqual(stopped.exception.code, "SOURCE_COMPILE_UNAVAILABLE")
        self.assertTrue(
            any("install clang++" in action for action in stopped.exception.recommended_actions)
        )
        self.assertTrue(
            any("--skip-compile" in action for action in stopped.exception.recommended_actions)
        )

    def test_explicit_skip_is_recorded_once_in_release_notes(self):
        class Record:
            notes = ""
            saves = 0

            def save(self):
                self.saves += 1

        record = Record()
        with patch.object(
            pin_bump.releases, "record_for_checkout", return_value=record
        ):
            pin_bump._record_compile_skip(Path("/vendor"))
            pin_bump._record_compile_skip(Path("/vendor"))
        self.assertIn("--skip-compile", record.notes)
        self.assertEqual(record.saves, 1)

    def test_completed_compile_is_skipped_on_resume_when_tree_is_unchanged(self):
        state = self._state()
        with patch.object(
            pin_bump, "_compile_tree_oid", return_value="tree-oid"
        ) as tree_oid:
            changed = pin_bump._rewind_compile_if_tree_changed(
                state, engine="llamacpp", vendor_root=Path("/vendor")
            )
        self.assertFalse(changed)
        self.assertEqual(state.next_phase, "reaudit")
        self.assertIn("compile", state.completed_phases)
        tree_oid.assert_called_once()

    def test_changed_tree_rewinds_to_compile(self):
        state = self._state(
            completed_phases=[
                "preflight",
                "declare",
                "pull",
                "audit",
                "patch-lint",
                "coverage",
                "apply",
                "compile",
                "reaudit",
                "complete",
            ],
            next_phase="complete",
        )
        with patch.object(pin_bump, "_compile_tree_oid", return_value="new-tree-oid"):
            changed = pin_bump._rewind_compile_if_tree_changed(
                state, engine="llamacpp", vendor_root=Path("/vendor")
            )
        self.assertTrue(changed)
        self.assertEqual(state.next_phase, "compile")
        self.assertNotIn("compile", state.completed_phases)
        self.assertNotIn("reaudit", state.completed_phases)
        self.assertNotIn("complete", state.completed_phases)
        self.assertEqual(state.compile_tree_oid, "")
        self.assertEqual(state.compile_status, "")

    def test_compile_identity_covers_component_trees(self):
        """A component fix (same vendor tree) must change the compile identity, so a passed compile and lane build
        are rebuilt on --resume rather than reused."""
        with (
            patch.object(pin_bump, "_git", return_value="pin"),
            patch.object(pin_bump.source_identity, "git_tree_oid", return_value="vendor-oid"),
            patch.object(pin_bump, "_selected_file_patches", return_value=[]),
            patch.object(pin_bump.patch_rebase, "_overlay_texts", return_value={}),
        ):
            with patch.object(pin_bump, "_radiance_build_inputs", return_value="bbb"):
                before = pin_bump._compile_tree_oid("radiance", Path("/vendor"), ())
            with patch.object(pin_bump, "_radiance_build_inputs", return_value="ccc"):
                after = pin_bump._compile_tree_oid("radiance", Path("/vendor"), ())
            with patch.object(pin_bump, "_component_tree_ids", return_value=[]):
                vendor_only = pin_bump._compile_tree_oid("llamacpp", Path("/vendor"), ())
        self.assertNotEqual(before, after)
        self.assertEqual(vendor_only, "vendor-oid")

    def test_build_inputs_follow_content_across_controller_commits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _init_repo(root)

            def commit(relative):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("input")
                _git(root, "add", relative)
                _git(root, "commit", "-m", relative)
                return pin_bump._radiance_build_inputs(root)

            from bigcherry.release.runtime_assets import SHIPPED_DATA
            before = commit("engines/radiance/components/example/main.cpp")
            for other in ("releases/v2.json", "engines/radiance/components/example/README.md",
                          "docs/notes.md", "unrelated.py"):
                self.assertEqual(commit(other), before, other)
            for source in (*(f"engines/radiance/{name}" for name in SHIPPED_DATA),
                           "engines/radiance/components/kernel-shared/data.h",
                           "engines/radiance/patches/example/patch.py",
                           "tools/bigcherry/campaign/build.py"):
                after = commit(source)
                self.assertNotEqual(after, before, source)
                before = after

    def test_component_tree_ids_name_every_radiance_component(self):
        ids = pin_bump._component_tree_ids("radiance")
        names = {entry.split("=", 1)[0] for entry in ids}
        self.assertIn("moe-remote", names)
        self.assertTrue(all(len(entry.split("=", 1)[1]) == 40 for entry in ids))


    def test_changed_patch_inputs_rewind_compile_resume_to_pull(self):
        state = self._state(
            completed_phases=[
                "preflight",
                "declare",
                "pull",
                "audit",
                "patch-lint",
                "coverage",
                "apply",
            ],
            next_phase="compile",
            compile_tree_oid="",
            compile_status="",
        )
        stale = pin_bump.patch_rebase.StaleRebaseReportError("patch digest changed")
        with (
            patch.object(pin_bump.patch_rebase, "load_report", return_value={}),
            patch.object(
                pin_bump.patch_rebase, "_require_fresh", side_effect=stale
            ),
            patch.object(
                pin_bump, "_remove_bigcherry_untracked_source"
            ) as remove_owned,
        ):
            changed = pin_bump._rewind_compile_resume_if_inputs_changed(
                state,
                engine="llamacpp",
                vendor_root=Path("/vendor"),
                recipe_report_path=Path("/report"),
            )
        self.assertTrue(changed)
        self.assertEqual(state.next_phase, "pull")
        self.assertEqual(state.completed_phases, ["preflight", "declare"])
        self.assertEqual(state.coverage_report_sha256, "")
        self.assertEqual(state.compile_tree_oid, "")
        remove_owned.assert_called_once()

    def test_historical_completed_bump_is_not_retroactively_rerun(self):
        state = self._state(
            completed_phases=[
                "preflight",
                "declare",
                "pull",
                "audit",
                "patch-lint",
                "coverage",
                "apply",
                "reaudit",
                "complete",
            ],
            next_phase="complete",
            compile_tree_oid="",
            compile_status="",
        )
        with patch.object(pin_bump, "_compile_tree_oid") as tree_oid:
            changed = pin_bump._rewind_compile_if_tree_changed(
                state, engine="llamacpp", vendor_root=Path("/vendor")
            )
        self.assertFalse(changed)
        self.assertEqual(state.next_phase, "complete")
        tree_oid.assert_not_called()


class _Record:
    stage = "pulled"
    audit: dict = {}
    notes = ""
    revision = "a" * 40

    def slug(self):
        return "b10680"

    def advance_to(self, stage):
        self.stage = stage

    def save(self):
        return None


class LaneBuildPhaseTests(unittest.TestCase):
    """MEN16: pin-bump builds the bumped engine through its lane (a fake build runner) and smokes that build."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        base = Path(self._dir.name)
        self.root = base / "vendor"
        self.report_dir = base / "report"
        self.dispositions = base / "dispositions"
        self.root.mkdir()
        self.dispositions.mkdir()
        _init_repo(self.root)
        self.record = _Record()
        self.record.notes = ""
        self.lane_calls: list[dict] = []
        self.commit_marks: list[int] = []
        self.fail_lane: Exception | None = None
        self.order: list[str] = []

    def _fake_lane(self, **kwargs):
        self.lane_calls.append(kwargs)
        self.order.append("lane-build")
        if self.fail_lane is not None:
            raise self.fail_lane
        return pin_bump.LaneBuildOutcome(
            build_plan_id="plan-123", build_dir=Path("/builds/slice/plan-123"), binary_sha256="f" * 64)

    def _run(self, *, cpu_phase=None, compile_phase=None, tree=None, **kwargs):
        clean_report = {"checks": [], "summary": {}, "patches": []}
        known_good = pin_bump.patch_rebase.ApplyKnownGoodResult(
            ok=True, selected_patch_ids=(), known_good_patch_ids=(), partial=False)

        def default_cpu_phase(**cpu_kwargs):
            self.order.append("cpu-smoke")

        arguments = {
            "cpu_smoke_build": None, "skip_cpu_smoke": False, "accept": False, "platform_name": "linux-radiance",
            "build_name": "stock", "engine": "llamacpp", "target_ref": "b10680", "root": self.root,
            "dispositions_dir": self.dispositions, "report_dir": self.report_dir,
        }
        arguments.update(kwargs)
        with ExitStack() as stack:
            for target in (
                patch.object(pin_bump, "acquire_maintenance_lock", return_value=nullcontext()),
                patch.object(pin_bump, "run_phase_preflight", return_value=("b10502", "b" * 40)),
                patch.object(pin_bump, "run_phase_declare", return_value="c" * 40),
                patch.object(pin_bump, "_selector_patch_ids", return_value=("0100_x",)),
                patch.object(pin_bump, "_sync_campaign_mirror"),
                patch.object(pin_bump, "run_phase_drift"),
                patch("bigcherry.cli.source.cmd_pull", return_value=0),
                patch("bigcherry.source.audit.audit", return_value=clean_report),
                patch("bigcherry.source.audit.passed", return_value=True),
                patch.object(pin_bump.releases, "record_for_checkout", return_value=self.record),
                patch.object(pin_bump.patch_rebase, "run_rebase_check", return_value=clean_report),
                patch.object(pin_bump.patch_rebase, "apply_known_good", return_value=known_good),
                patch.object(
                    pin_bump, "classify_patch_coverage",
                    return_value={"complete": True, "outstanding": [], "composition_only_patch_ids": []}),
                patch.object(pin_bump, "run_patch_tests", return_value=[]),
                patch.object(pin_bump, "_write_release_doc_best_effort"),
                patch.object(pin_bump, "_commit_release_records", side_effect=self._commit_mark),
                patch.object(pin_bump, "run_phase_compile", return_value="compiled-tree-oid", side_effect=compile_phase),
                patch.object(pin_bump, "_compile_tree_oid", return_value="compiled-tree-oid", side_effect=tree),
                patch.object(pin_bump, "execute_lane_build", side_effect=self._fake_lane),
                patch.object(pin_bump, "run_phase_cpu_smoke", side_effect=cpu_phase or default_cpu_phase),
            ):
                self.cpu_mock = stack.enter_context(target)
            return pin_bump.run(**arguments)

    def _failing_cpu_phase(self, **kwargs):
        raise pin_bump.PinBumpStop("cpu-smoke", "CPU_SMOKE_FAILED", "synthetic")

    def _commit_mark(self, **kwargs):
        # how many lane builds had run when the release records were committed
        self.commit_marks.append(len(self.lane_calls))

    def test_the_runs_own_release_records_are_committed_before_the_lane_build(self):
        # The lane build refuses a dirty controller tree, and by then the run has written its own release records:
        # committing them only at the end made a bump stop at its own lane build on every first run.
        self._run()
        self.assertEqual(self.commit_marks[0], 0, "the records are committed before the lane build, not only after it")
        self.assertEqual(self.commit_marks[-1], 1, "and again at completion")

    def test_through_build_pauses_before_smoke(self):
        result = self._run(through_build=True)
        self.assertEqual(self.order, ["lane-build"])
        self.assertEqual(result.state.next_phase, "cpu-smoke")
        self.assertNotIn("complete", result.state.completed_phases)
        self._run(resume=True)
        self.assertEqual(self.order, ["lane-build", "cpu-smoke"])

    def test_radiance_compile_and_cpu_smoke_share_one_canonical_lane(self):
        import hashlib
        from bigcherry.core import engines, paths
        build_dir = self.root.parent / "canonical"
        binary = build_dir / engines.load(paths.REPO_ROOT, "radiance").serve.binary
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"canonical launcher")
        original_lane = self._fake_lane
        def build(**kwargs):
            original_lane(**kwargs)
            return pin_bump.LaneBuildOutcome("plan-123", build_dir, hashlib.sha256(binary.read_bytes()).hexdigest(), "a" * 64)
        self._fake_lane = build
        def compile(**kwargs):
            self.assertEqual(kwargs["canonical_build"](), build_dir)
            self.assertEqual(kwargs["canonical_build"](), build_dir)
            self.order.append("component-checks")
            return "compiled-tree-oid"
        def hardware_checks(**kwargs):   # RUM46: radiance declares hardware checks; a bump runs them on this build
            self.order.append("hardware-checks")
            self.assertEqual(kwargs["state"].lane_build_dir, str(build_dir))
        with (
            patch.object(pin_bump, "run_phase_hardware_checks", side_effect=hardware_checks),
            patch.object(pin_bump, "require_clean_controller_checkout"),
            patch("bigcherry.release.runtime_assets.candidate_payload_sha256", return_value="a" * 64),
        ):
            result = self._run(engine="radiance", source_name="radiance", compile_phase=compile)
        self.assertEqual(self.order, ["lane-build", "component-checks", "cpu-smoke", "hardware-checks"])
        self.assertEqual(result.state.hardware_checks_status, "passed")
        self.assertEqual(len(self.lane_calls), 1)
        self.assertEqual(self.cpu_mock.call_args.kwargs["build_dir"], build_dir)
        self.assertEqual(result.state.lane_build_status, "passed")
        self.assertEqual(result.state.lane_build_payload_sha256, "a" * 64)
        self.assertEqual(pin_bump.PinBumpState.load(self.report_dir).lane_build_payload_sha256, "a" * 64)

    def test_resume_reuses_verified_build_but_retries_failed_checks(self):
        self._retry_checks("a" * 64, 1)

    def test_resume_rebuilds_changed_payload(self):
        self._retry_checks("b" * 64, 2)

    def test_changed_after_compile_rechecks_replacement(self):
        self._retry_checks("a" * 64, 2, corrupt_at=1)

    def test_changed_before_smoke_rechecks_replacement(self):
        self._retry_checks("a" * 64, 2, corrupt_at=2)

    def test_dirty_checkout_refuses_saved_build(self):
        self._retry_checks("a" * 64, 1, dirty=True)

    def test_inputs_moving_during_build_leave_no_checkpoint(self):
        with self.assertRaisesRegex(pin_bump.PinBumpStop, "inputs changed"):
            self._run(tree=["before", "after"])
        saved = pin_bump.PinBumpState.load(self.report_dir)
        self.assertFalse(saved.lane_build_status)
        self.assertFalse(saved.lane_build_dir)

    def test_identity_change_during_checks_preserves_old_checkpoint_and_rebuilds(self):
        self._retry_checks("a" * 64, 2, drift=True)

    def _retry_checks(self, current_payload, expected_builds, corrupt_at=None, dirty=False, drift=False):
        import hashlib
        from bigcherry.core import engines, paths
        directory = self.root.parent / "candidate"
        binary = directory / engines.load(paths.REPO_ROOT, "radiance").serve.binary
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"launcher")
        original = self._fake_lane

        def build(**kwargs):
            original(**kwargs)
            return pin_bump.LaneBuildOutcome("plan", directory, hashlib.sha256(binary.read_bytes()).hexdigest(), "a" * 64)

        self._fake_lane = build
        def checks(**kwargs):
            self.assertEqual(kwargs["canonical_build"](), directory)
            self.order.append("checks")
            if not drift and self.order.count("checks") == 1:
                raise pin_bump.PinBumpStop("compile", "SOURCE_COMPILE_FAILED", "interrupted")
            return "compiled-tree-oid"

        args = dict(engine="radiance", source_name="radiance", compile_phase=checks)
        if drift:
            with self.assertRaisesRegex(pin_bump.PinBumpStop, "changed during component checks"):
                self._run(tree=["old", "old"], **args)
            self.assertEqual(pin_bump.PinBumpState.load(self.report_dir).compile_tree_oid, "old")
        else:
            with self.assertRaises(pin_bump.PinBumpStop):
                self._run(**args)
        self.assertEqual(pin_bump.PinBumpState.load(self.report_dir).lane_build_status, "built")
        hashes = [current_payload] + ["a" * 64] * 5
        if corrupt_at:
            hashes[corrupt_at] = "b" * 64
        with (
            patch.object(pin_bump, "require_clean_controller_checkout") as clean,
            patch.object(pin_bump.patch_rebase, "load_report"),
            patch.object(pin_bump.patch_rebase, "_require_fresh") as fresh,
            patch("bigcherry.release.runtime_assets.candidate_payload_sha256", side_effect=hashes),
            patch.object(pin_bump, "run_phase_hardware_checks"),
        ):
            if dirty:
                clean.side_effect = pin_bump.PinBumpStop("preflight", "CONTROLLER_DIRTY", "dirty")
                with self.assertRaisesRegex(pin_bump.PinBumpStop, "dirty"):
                    self._run(resume=True, **args)
                self.assertEqual(self.commit_marks[-1], 1)
                self.assertEqual(self.order.count("checks"), 1)
                return
            result = self._run(resume=True, **args)
        self.assertTrue(fresh.call_args.kwargs["already_applied"])
        self.assertEqual(len(self.lane_calls), expected_builds)
        self.assertEqual(self.order.count("checks"), 3 if corrupt_at else 2)
        self.assertEqual(result.state.lane_build_status, "passed")

    def test_phase_order_puts_lane_build_between_compile_and_cpu_smoke(self):
        phases = pin_bump.PHASES
        self.assertEqual(phases.index("evidence"), phases.index("compile") + 1)
        self.assertEqual(phases.index("lane-build"), phases.index("evidence") + 1)
        self.assertEqual(phases.index("cpu-smoke"), phases.index("lane-build") + 1)

    def test_builds_the_lane_then_smokes_that_build_and_records_it(self):
        result = self._run()
        self.assertEqual(self.order, ["lane-build", "cpu-smoke"])
        self.assertEqual(len(self.lane_calls), 1)
        self.assertEqual(self.lane_calls[0]["lane"], "bigcherry:stock:linux-radiance")
        self.assertEqual(self.lane_calls[0]["engine"], "llamacpp")
        self.assertEqual(self.cpu_mock.call_args.kwargs["build_dir"], Path("/builds/slice/plan-123"))
        state = pin_bump.PinBumpState.load(self.report_dir)
        for loaded in (result.state, state):
            self.assertEqual(loaded.lane_build_status, "passed")
            self.assertEqual(loaded.lane_build_plan_id, "plan-123")
            self.assertEqual(loaded.lane_build_binary_sha256, "f" * 64)
            self.assertEqual(Path(loaded.lane_build_dir), Path("/builds/slice/plan-123"))
        saved = json.loads((self.report_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["lane_build"]["build_plan_id"], "plan-123")
        self.assertEqual(saved["lane_build"]["build"], "stock")
        self.assertIn("build_plan_id=plan-123", self.record.notes)
        self.assertNotIn("/builds/", self.record.notes)  # no local build path in the release record
        self.assertIn("binary_sha256=" + "f" * 64, self.record.notes)
        self.assertIn("bigcherry:stock:linux-radiance", self.record.notes)
        completed = result.state.completed_phases
        self.assertLess(completed.index("compile"), completed.index("lane-build"))
        self.assertLess(completed.index("lane-build"), completed.index("cpu-smoke"))

    def test_cpu_smoke_build_override_skips_the_lane_build_and_is_recorded(self):
        result = self._run(cpu_smoke_build=Path("/my/build"), build_name=None, platform_name=None)
        self.assertEqual(self.lane_calls, [])
        self.assertEqual(result.state.lane_build_status, "skipped-by-override")
        self.assertEqual(self.cpu_mock.call_args.kwargs["build_dir"], Path("/my/build"))
        saved = json.loads((self.report_dir / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["lane_build"]["status"], "skipped-by-override")
        self.assertEqual(Path(saved["cpu_smoke"]["build_override"]), Path("/my/build"))
        self.assertIn("override", self.record.notes)

    def test_skip_cpu_smoke_needs_no_build(self):
        result = self._run(skip_cpu_smoke=True, build_name=None, platform_name=None)
        self.assertEqual(self.lane_calls, [])
        self.assertEqual(result.state.lane_build_status, "skipped")
        self.assertEqual(result.state.cpu_smoke_status, "skipped")

    def test_missing_build_or_platform_is_refused_before_any_phase(self):
        for kwargs, missing in (
            ({"build_name": None}, ["--build"]),
            ({"platform_name": None}, ["--platform"]),
            ({"build_name": None, "platform_name": None}, ["--build", "--platform"]),
        ):
            with self.subTest(missing=missing):
                with self.assertRaises(pin_bump.PinBumpStop) as stopped:
                    self._run(**kwargs)
                self.assertEqual(stopped.exception.code, "LANE_BUILD_INPUT_MISSING")
                self.assertEqual(stopped.exception.evidence["missing"], missing)
        self.assertEqual(self.lane_calls, [])
        self.assertFalse((self.report_dir / "state.json").exists())

    def test_build_failure_stops_with_lane_build_failed_and_resume_retries_it(self):
        self.fail_lane = pin_bump.LaneBuildError("build", "RuntimeError: ninja: build stopped")
        with self.assertRaises(pin_bump.PinBumpStop) as stopped:
            self._run()
        self.assertEqual(stopped.exception.code, "LANE_BUILD_FAILED")
        self.assertEqual(stopped.exception.phase, "lane-build")
        self.assertEqual(stopped.exception.evidence["lane"], "bigcherry:stock:linux-radiance")
        saved = pin_bump.PinBumpState.load(self.report_dir)
        self.assertEqual(saved.next_phase, "lane-build")
        self.assertEqual(saved.lane_build_status, "")
        self.assertEqual(self.order, ["lane-build"])
        self.fail_lane = None
        result = self._run(resume=True, build_name=None, platform_name=None)
        self.assertEqual(self.lane_calls[-1]["lane"], "bigcherry:stock:linux-radiance")
        self.assertEqual(result.state.lane_build_status, "passed")
        self.assertEqual(self.order, ["lane-build", "lane-build", "cpu-smoke"])

    def test_unplannable_lane_stops_with_its_own_code(self):
        self.fail_lane = pin_bump.LaneBuildError("request", "no [build.nope]")
        with self.assertRaises(pin_bump.PinBumpStop) as stopped:
            self._run(build_name="nope")
        self.assertEqual(stopped.exception.code, "LANE_BUILD_REQUEST_INVALID")

    def test_cpu_smoke_failure_resumes_on_the_saved_build_without_rebuilding(self):
        with self.assertRaises(pin_bump.PinBumpStop) as stopped:
            self._run(cpu_phase=self._failing_cpu_phase)
        self.assertEqual(stopped.exception.code, "CPU_SMOKE_FAILED")
        self.assertEqual(len(self.lane_calls), 1)
        result = self._run(resume=True, build_name=None, platform_name=None)
        self.assertEqual(len(self.lane_calls), 1)
        self.assertEqual(self.cpu_mock.call_args.kwargs["build_dir"], Path("/builds/slice/plan-123"))
        self.assertEqual(result.state.cpu_smoke_status, "passed")

    def test_resume_reuses_saved_build_profile_and_refuses_a_different_one(self):
        self.fail_lane = pin_bump.LaneBuildError("build", "boom")
        with self.assertRaises(pin_bump.PinBumpStop):
            self._run()
        with self.assertRaises(pin_bump.PinBumpStop) as stopped:
            self._run(resume=True, build_name="control")
        self.assertEqual(stopped.exception.code, "RESUME_BUILD_MISMATCH")
        self.assertEqual(stopped.exception.evidence, {"resumed_build": "control", "state_build": "stock"})
        self.fail_lane = None
        self._run(resume=True, build_name=None, platform_name=None)
        self.assertEqual(self.lane_calls[-1]["lane"], "bigcherry:stock:linux-radiance")

    def test_resume_refuses_an_override_after_the_lane_build_passed(self):
        with self.assertRaises(pin_bump.PinBumpStop):
            self._run(cpu_phase=self._failing_cpu_phase)
        with self.assertRaises(pin_bump.PinBumpStop) as stopped:
            self._run(resume=True, cpu_smoke_build=Path("/other"))
        self.assertEqual(stopped.exception.code, "RESUME_CPU_SMOKE_BUILD_MISMATCH")

    def test_resume_reuses_a_saved_override_and_refuses_a_different_one(self):
        with self.assertRaises(pin_bump.PinBumpStop):
            self._run(cpu_phase=self._failing_cpu_phase, cpu_smoke_build=Path("/my/build"), build_name=None)
        with self.assertRaises(pin_bump.PinBumpStop) as stopped:
            self._run(resume=True, cpu_smoke_build=Path("/other"), build_name=None)
        self.assertEqual(stopped.exception.code, "RESUME_CPU_SMOKE_BUILD_MISMATCH")
        self._run(resume=True, build_name=None, platform_name=None)
        self.assertEqual(self.lane_calls, [])
        self.assertEqual(self.cpu_mock.call_args.kwargs["build_dir"], Path("/my/build"))

    def test_run_phase_lane_build_maps_errors_to_codes(self):
        for kind, code in (("build", "LANE_BUILD_FAILED"), ("request", "LANE_BUILD_REQUEST_INVALID")):
            with self.subTest(kind=kind):
                with patch.object(pin_bump, "execute_lane_build", side_effect=pin_bump.LaneBuildError(kind, "x")):
                    with self.assertRaises(pin_bump.PinBumpStop) as stopped:
                        pin_bump.run_phase_lane_build(engine="radiance", lane="a:b:c", run_id="r", target_ref="b1")
                self.assertEqual(stopped.exception.code, code)

    def test_tree_change_rewinds_lane_build(self):
        state = pin_bump.PinBumpState(
            schema_version=3, run_id="r", from_ref="a", from_sha="", to_ref="b", to_sha="", transition_commit="",
            tree_name="local", tree_path="/t",
            completed_phases=["compile", "lane-build", "cpu-smoke"], next_phase="reaudit",
            compile_tree_oid="old", lane_build_status="passed", lane_build_plan_id="p", lane_build_dir="/d")
        with patch.object(pin_bump, "_compile_tree_oid", return_value="new"):
            self.assertTrue(pin_bump._rewind_compile_if_tree_changed(state, engine="llamacpp", vendor_root=Path("/v")))
        self.assertEqual((state.next_phase, state.lane_build_status, state.lane_build_dir), ("compile", "", ""))
        self.assertNotIn("lane-build", state.completed_phases)


class PatchTestSelectionTests(unittest.TestCase):
    """MEN24: a bump runs only the bumped engine's offline patch tests, central and in its packages (RUM56)."""

    REPO = Path(__file__).resolve().parents[3]

    def test_radiance_bump_selects_only_radiance_tests(self) -> None:
        selected = pin_bump.select_patch_tests(self.REPO, "radiance")
        self.assertIn("tools/tests/patch/test_radiance_patch_packages.py", selected)
        self.assertTrue(all(name.startswith(("tools/tests/patch/test_radiance_", "engines/radiance/patches/"))
                            for name in selected), selected)

    def test_llamacpp_bump_excludes_radiance_tests(self) -> None:
        selected = pin_bump.select_patch_tests(self.REPO, "llamacpp")
        self.assertTrue(selected)
        self.assertFalse([name for name in selected if "radiance" in name])

    def test_every_central_file_belongs_to_one_engine(self) -> None:
        central = {p.relative_to(self.REPO).as_posix() for p in (self.REPO / pin_bump.PATCH_TESTS_DIR).glob("test_*.py")}
        radiance = {n for n in pin_bump.select_patch_tests(self.REPO, "radiance") if n.startswith("tools/")}
        llamacpp = set(pin_bump.select_patch_tests(self.REPO, "llamacpp"))
        self.assertFalse(radiance & llamacpp)
        self.assertEqual(radiance | llamacpp, central)

    def test_a_failing_test_in_a_package_fails_the_check_and_an_archived_one_is_not_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def write(relative: str, body: str) -> None:
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                (root / relative).write_text(body, encoding="utf-8")
            write("tools/tests/patch/test_radiance_ok.py", "def test_ok():\n    pass\n")
            write("engines/radiance/patches/rad0001_x/tests/test_rad0001_x.py", "def test_broken():\n    assert 0\n")
            write("engines/radiance/patches/archive/rad0002_y/tests/test_rad0002_y.py", "def test_old():\n    assert 0\n")
            context = type("Context", (), {"work_root": root / "work"})()
            with patch.object(pin_bump.ProjectContext, "resolve", return_value=context):
                failing = pin_bump.run_patch_tests(root, "radiance")
        self.assertEqual(len(failing), 1, failing)
        self.assertIn("test_broken", failing[0])


if __name__ == "__main__":
    unittest.main()
