"""New evidence bundles carry what their content needs (tools/docs/check_evidence.py, BRL02)."""
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("check_evidence", Path("tools/docs/check_evidence.py"))
evidence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evidence)

PROSE = "# T\n\nScope: x\nRevision: abc\nLimits: one run\n"


def bundle(root: Path, readme: str, files: dict[str, str] | None = None, manifest: dict | None = None,
           sums: bool = False) -> Path:
    root.mkdir(exist_ok=True)
    (root / "README.md").write_text(readme)
    for name, text in (files or {}).items():
        (root / name).write_text(text)
    if manifest is not None:
        (root / "manifest.json").write_text(json.dumps(manifest))
    if sums:
        (root / "SHA256SUMS").write_text("".join(
            f"{hashlib.sha256((root / name).read_bytes()).hexdigest()}  {name}\n" for name in files))
    return root


HARDWARE = {"schema_version": 1, "kind": "non-patch-hardware-verification", "plan_item_ids": ["X01"],
            "hardware": "card", "result": "pass", "provenance_unknown": "run by hand"}


class EvidenceBundleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_prose_and_static_checks(self):
        self.assertEqual(evidence.check(bundle(self.tmp / "a", PROSE)), [])
        self.assertEqual(len(evidence.check(bundle(self.tmp / "b", "# T\n"))), 3)
        static = PROSE + "Evidence: static check\n"
        self.assertEqual(evidence.check(bundle(self.tmp / "c", static)), ["a static check needs its steps in a code block"])
        self.assertEqual(evidence.check(bundle(self.tmp / "d", static + "```\ngrep x y\n```\n")), [])

    def test_payload_needs_matching_checksums(self):
        files = {"rates.tsv": "1\n"}
        self.assertIn("SHA256SUMS is missing", evidence.check(bundle(self.tmp / "a", PROSE, files))[0])
        good = bundle(self.tmp / "b", PROSE, files, sums=True)
        self.assertEqual(evidence.check(good), [])
        (good / "rates.tsv").write_text("2\n")
        self.assertEqual(evidence.check(good), ["rates.tsv does not match its checksum in SHA256SUMS"])

    def test_hardware_runs_need_identity_result_and_provenance(self):
        self.assertEqual(evidence.check(bundle(self.tmp / "whole", "# T\n", manifest=HARDWARE)), [])
        for key, message in (("hardware", "no hardware"), ("result", "no result"),
                             ("provenance_unknown", "neither provenance")):
            with self.subTest(key=key):
                broken = {k: v for k, v in HARDWARE.items() if k != key}
                self.assertIn(message, " ".join(evidence.check(bundle(self.tmp / key, "# T\n", manifest=broken))))

    def test_release_acceptance_and_bad_provenance(self):
        doc = {**HARDWARE, "kind": "release-acceptance", "provenance": {"schema_version": 2}}
        found = " ".join(evidence.check(bundle(self.tmp / "a", "# T\n", manifest=doc)))
        self.assertIn("no release_id", found)
        self.assertIn("missing provenance namespace", found)

    def test_history_is_not_judged_and_new_bundles_pass(self):
        self.assertFalse(evidence.dated_after_cutover("2026-09-04-gp11-native-baseline"))
        self.assertFalse(evidence.dated_after_cutover("pha02-rccl-source-audit-20260909"))
        self.assertEqual(evidence.main([]), 0)
