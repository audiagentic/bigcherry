"""MEN28 offline evidence report: one G4 authority, never a stop, no GPU."""
from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from bigcherry.build import logs
from bigcherry.campaign import lane
from bigcherry.core import config
from bigcherry.patch import build_evidence, gates
from bigcherry.release import pin_bump
from bigcherry.source.workspace import SourcePlan


class EvidenceGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        path = self.root / "recipes.toml"
        path.write_text(
            """version = 2
engine = "radiance"
pinned = "v1.17.0"
[patch-set.valid]
patches = ["rad0002_moe_remote_handoff", "rad0011_plan_memory"]
[patch-set.experimental]
patches = ["rad0005_mp4_ffmpeg6_writer"]
required-state = "untested"
[source.radiance]
overlay = false
patch-sets = ["valid", "experimental"]
""", encoding="utf-8")
        self.cfg = config.load(path)
        self.descriptors = {x: SimpleNamespace(patch_id=x) for x in (
            "rad0002_moe_remote_handoff", "rad0011_plan_memory"
        )}

    def _evaluate(self, responses):
        def g4(ctx):
            return responses[ctx.descriptor.patch_id]
        with (
            patch.object(build_evidence.registry, "load_registry", return_value=SimpleNamespace(by_id=self.descriptors)),
            patch.object(build_evidence.patchset, "resolve_exact", return_value=object()),
            patch.object(gates, "evaluate_evidence_gate", side_effect=g4) as shared,
        ):
            outcome = build_evidence.evaluate_source(
                engine="radiance", cfg=self.cfg, source_name="radiance",
                patches_dir=self.root, pinned_ref="v1.17.0",
            )
        self.assertEqual(shared.call_count, 2)
        self.assertEqual(tuple(c.args[0].intent for c in shared.call_args_list),
                         (gates.GateIntent.BUILD,) * 2)
        return outcome

    def test_stale_and_missing_records_are_warnings_that_name_the_patch_and_what_is_missing(self):
        bad = gates.GateResult(gates.GateId.G4, gates.GateStatus.FAIL, "evidence",
                               "patch.catalog", ("stale record: wrong pin",))
        missing = gates.GateResult(gates.GateId.G4, gates.GateStatus.BLOCKED,
                                   "evidence", "patch.catalog", ("no record",))
        outcome = self._evaluate(dict.fromkeys(self.descriptors, bad) |
                                 {"rad0011_plan_memory": missing})
        self.assertEqual(outcome.skipped, (("experimental", "untested"),))
        record = outcome.record()
        self.assertEqual((record["result"], record["warning_count"]), ("warnings", 2))
        self.assertIn({"patch": "rad0011_plan_memory", "reason": "no record"}, record["warnings"])
        printed = "\n".join(build_evidence.report_lines(outcome))
        self.assertIn("warning: rad0002_moe_remote_handoff: stale record: wrong pin", printed)
        self.assertIn("warning: rad0011_plan_memory: no record", printed)
        self.assertIn("evidence check skipped for set experimental (required-state untested)", printed)

    def test_a_build_warns_saves_the_record_and_goes_on_to_materialize(self):
        (self.root / "config").mkdir()
        (self.root / "config" / "release.toml").write_text("release fixture\n")
        ctx = SimpleNamespace(engine="radiance", project_root=self.root,
                              patches_root=self.root, upstream_repo=self.root,
                              work_root=self.root)
        spec = lane.CampaignLaneExecutionSpec(
            source_name="radiance", build_name="stock",
            platform_name="test", architectures=())
        audit = build_evidence.EvidenceAudit(
            "radiance", "radiance", "v1.17.0", tuple(self.descriptors),
            (("rad0002_moe_remote_handoff", "missing evidence"),), ())
        fake_logs = SimpleNamespace(
            lane="some-lane", summary={"lanes": {"some-lane": {}}}, save=MagicMock())
        token = logs.current.set(fake_logs)
        self.addCleanup(logs.current.reset, token)
        with (
            patch.object(lane.campaign_source, "source_plan_for",
                         return_value=SourcePlan("v1.17.0", False, tuple(self.descriptors))),
            patch.object(lane.UpstreamRepository, "resolve_ref", return_value="a" * 40),
            patch.object(lane.campaign_source, "resolve_materialization_identity", return_value={}),
            patch.object(lane.campaign_source, "materialization_plan_id", return_value="test-source"),
            patch.object(lane.build_evidence, "evaluate_source", return_value=audit),
            patch.object(lane.campaign_plan, "materialize_stage_graph",
                         side_effect=LookupError("beyond the report")),
        ):
            buffer = io.StringIO()
            with redirect_stderr(buffer), self.assertRaisesRegex(LookupError, "beyond the report"):
                lane._execute_materialize_phase(
                    spec, cfg=self.cfg, context=ctx, store=object(), run_id="test",
                    campaign_root=self.root, resource_root=self.root,
                    project_revision="", local_provenance_class="development")
        self.assertIn("warning: rad0002_moe_remote_handoff: missing evidence", buffer.getvalue())
        saved = fake_logs.summary["lanes"]["some-lane"]["evidence_gate"]
        self.assertEqual(saved["warnings"], [{"patch": "rad0002_moe_remote_handoff", "reason": "missing evidence"}])


class PinBumpEvidencePhaseTests(unittest.TestCase):
    def test_missing_records_are_recorded_and_the_bump_goes_on(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = SimpleNamespace(evidence_gate={}, save=MagicMock())
            audit = build_evidence.EvidenceAudit(
                "radiance", "radiance", "v1.17.0", ("rad0002_moe_remote_handoff",),
                (("rad0002_moe_remote_handoff", "stale record"),), ())
            with (
                patch.object(pin_bump.engines, "load",
                             return_value=SimpleNamespace(recipes_path=lambda root: root / "recipes.toml",
                                                          patches_root=lambda root: root / "patches",
                                                          promotion_source="radiance")),
                patch("bigcherry.core.config.load", return_value=SimpleNamespace(sources={"radiance": object()})),
                patch.object(pin_bump.releases, "record_for_checkout", return_value=record),
                patch.object(pin_bump.build_evidence, "evaluate_source", return_value=audit),
            ):
                capture = io.StringIO()
                with redirect_stdout(capture):
                    result = pin_bump.run_phase_evidence(
                        engine="radiance", source_name="radiance", target_ref="v1.17.0", to_sha="a" * 40,
                        repo_root=root, vendor_root=root, report_dir=root / "report")
            self.assertEqual(result["warning_count"], 1)
            self.assertEqual(record.evidence_gate, result)
            self.assertTrue((root / "report" / "evidence-gate.json").exists())
            self.assertIn("warning: rad0002_moe_remote_handoff: stale record", capture.getvalue())


if __name__ == "__main__":
    unittest.main()
