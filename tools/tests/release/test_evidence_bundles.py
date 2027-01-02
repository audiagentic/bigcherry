"""New evidence bundles carry what their content needs (tools/docs/check_evidence.py, BRL02)."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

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


def test_prose_and_static_checks(tmp_path):
    assert evidence.check(bundle(tmp_path / "a", PROSE)) == []
    assert len(evidence.check(bundle(tmp_path / "b", "# T\n"))) == 3
    static = PROSE + "Evidence: static check\n"
    assert evidence.check(bundle(tmp_path / "c", static)) == ["a static check needs its steps in a code block"]
    assert evidence.check(bundle(tmp_path / "d", static + "```\ngrep x y\n```\n")) == []


def test_payload_needs_matching_checksums(tmp_path):
    files = {"rates.tsv": "1\n"}
    assert "SHA256SUMS is missing" in evidence.check(bundle(tmp_path / "a", PROSE, files))[0]
    good = bundle(tmp_path / "b", PROSE, files, sums=True)
    assert evidence.check(good) == []
    (good / "rates.tsv").write_text("2\n")
    assert evidence.check(good) == ["rates.tsv does not match its checksum in SHA256SUMS"]


@pytest.mark.parametrize("key,message", [
    ("hardware", "no hardware"), ("result", "no result"), ("provenance_unknown", "neither provenance")])
def test_hardware_runs_need_identity_result_and_provenance(tmp_path, key, message):
    assert evidence.check(bundle(tmp_path / "a", "# T\n", manifest=HARDWARE)) == []
    broken = {k: v for k, v in HARDWARE.items() if k != key}
    assert message in " ".join(evidence.check(bundle(tmp_path / "b", "# T\n", manifest=broken)))


def test_release_acceptance_and_bad_provenance(tmp_path):
    doc = {**HARDWARE, "kind": "release-acceptance", "provenance": {"schema_version": 2}}
    found = " ".join(evidence.check(bundle(tmp_path / "a", "# T\n", manifest=doc)))
    assert "no release_id" in found and "missing provenance namespace" in found


def test_history_is_not_judged_and_new_bundles_pass():
    assert not evidence.dated_after_cutover("2026-09-04-gp11-native-baseline")
    assert not evidence.dated_after_cutover("pha02-rccl-source-audit-20260909")
    assert evidence.main([]) == 0
