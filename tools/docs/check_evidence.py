#!/usr/bin/env python3
"""Check new evidence bundles by what they hold (BRL02). Bundles dated up to CUTOVER are history and are not judged.

    PYTHONPATH=tools python3 tools/docs/check_evidence.py [docs/evidence/<bundle> ...]
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

from bigcherry.core import provenance

EVIDENCE = Path("docs/evidence")
CUTOVER = "2027-01-03"
PROSE_FIELDS = ("Scope:", "Revision:", "Limits:")
HARDWARE_KINDS = ("non-patch-hardware-verification", "release-acceptance")
SUMS = "SHA256SUMS"


def dated_after_cutover(name: str) -> bool:
    found = re.match(r"\d{4}-\d{2}-\d{2}", name)
    return bool(found) and found[0] > CUTOVER


def _checksums(bundle: Path, files: list[str]) -> list[str]:
    sums = bundle / SUMS
    if not sums.is_file():
        return [f"{SUMS} is missing; the bundle holds {len(files)} file(s) besides README.md and manifest.json"]
    listed: dict[str, str] = {}
    for line in sums.read_text(encoding="utf-8").splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:
            listed[parts[1].lstrip("*").removeprefix("./")] = parts[0]
    problems = [f"{name} is not listed in {SUMS}" for name in files if name not in listed]
    for name, digest in listed.items():
        path = bundle / name
        if not path.is_file():
            # large raw output stays outside the tree; its checksum is still recorded
            if not name.startswith(("artifacts/", "/", "<")):
                problems.append(f"{SUMS} lists {name}, which is not in the bundle")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            problems.append(f"{name} does not match its checksum in {SUMS}")
    return problems


def _manifest(bundle: Path) -> list[str]:
    try:
        doc = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        return [f"manifest.json cannot be read: {exc}"]
    if not isinstance(doc, dict) or not doc.get("kind"):
        return ["manifest.json has no kind"]
    if doc["kind"] not in HARDWARE_KINDS:
        return []  # patch validation and campaigns have their own writers and checks
    problems = [f"manifest.json has no {key}" for key in ("schema_version", "plan_item_ids", "hardware") if not doc.get(key)]
    if not (doc.get("result") or doc.get("verdict")):
        problems.append("manifest.json has no result or verdict")
    if doc["kind"] == "release-acceptance" and not doc.get("release_id"):
        problems.append("manifest.json has no release_id")
    if "provenance" in doc:
        try:
            provenance.validate(doc["provenance"])
        except provenance.ProvenanceError as exc:
            problems.append(f"manifest.json provenance: {exc}")
    elif not doc.get("provenance_unknown"):
        problems.append("manifest.json has neither provenance (schema 2) nor provenance_unknown (why it is not known)")
    return problems


def check(bundle: Path) -> list[str]:
    readme = bundle / "README.md"
    if not readme.is_file():
        return ["README.md is missing"]
    text = readme.read_text(encoding="utf-8")
    files = sorted(p.relative_to(bundle).as_posix() for p in bundle.rglob("*")
                   if p.is_file() and p.relative_to(bundle).as_posix() not in ("README.md", "manifest.json", SUMS))
    problems = []
    if (bundle / "manifest.json").is_file():
        problems += _manifest(bundle)
    else:
        problems += [f"README.md has no '{field}' line" for field in PROSE_FIELDS
                     if not re.search(rf"^[-*\s]*{field}\s*\S", text, re.M)]
        if re.search(r"^[-*\s]*Evidence:\s*static[- ]check", text, re.M | re.I) and "```" not in text:
            problems.append("a static check needs its steps in a code block")
    if files or (bundle / SUMS).is_file():
        problems += _checksums(bundle, files)
    return problems


def main(argv: list[str]) -> int:
    bundles = [Path(a) for a in argv] or sorted(
        p for p in EVIDENCE.iterdir() if p.is_dir() and dated_after_cutover(p.name))
    failed = [(b, problem) for b in bundles for problem in check(b)]
    for bundle, problem in failed:
        print(f"{bundle}: {problem}")
    print(f"{len(bundles)} bundle(s) checked, {len(failed)} problem(s)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
