"""Checks a documentation-only change still gets (BU11): generated pages, and the records this change touches.

    python .github/scripts/docs_checks.py [--base REF]

Generated pages are checked whole. Release events, planning items and the managed instruction blocks are checked only
where the change touches them (``--base``), so an older record never blocks an unrelated edit. Writes nothing; needs no
build."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GENERATORS = ("generate_config_pages.py", "generate_kernel_catalog.py", "generate_engine_enhancement_summaries.py")
MANAGED = re.compile(r"<!-- ag:managed:begin -->.*?<!-- ag:managed:end -->", re.S)


def changed_files(root: Path, base: str) -> list[str]:
    out = subprocess.run(["git", "-C", str(root), "diff", "--name-only", "--diff-filter=d", f"{base}...HEAD"],
                         check=True, capture_output=True, text=True).stdout
    return out.splitlines()


def event_problems(root: Path, changed: list[str]) -> list[str]:
    mine = [p for p in changed if p.startswith("docs/releases/events/") and p.endswith(".json")]
    if not mine:
        return []
    ids: dict[str, list[str]] = {}
    for path in sorted((root / "docs/releases/events").glob("*.json")):
        try:
            ids.setdefault(str(json.loads(path.read_text(encoding="utf-8"))["event-id"]), []).append(path.name)
        except (ValueError, KeyError, TypeError):
            ids.setdefault("", []).append(path.name)
    problems = []
    for name in mine:
        short = Path(name).name
        if short in ids.get("", []):
            problems.append(f"{name}: not a JSON object with an event-id")
        problems += [f"{name}: event-id {event} is also in {', '.join(n for n in names if n != short)}"
                     for event, names in ids.items() if event and short in names and len(names) > 1]
    return problems


def planning_problems(root: Path, changed: list[str]) -> list[str]:
    problems = []
    for name in changed:
        match = re.fullmatch(r"docs/planning/(active|completed)/[^/]+/(?:reviews/[^/]+/)?([A-Z]+\d+)\.md", name)
        if not match:
            continue
        text = (root / name).read_text(encoding="utf-8")
        front = re.match(r"---\n(.*?)\n---\n", text, re.S)
        fields = dict(re.findall(r"^([\w-]+): *['\"]?([^'\"\n]*)", front[1], re.M)) if front else {}
        if fields.get("id") != match[2]:
            problems.append(f"{name}: front matter id is {fields.get('id')!r}, the file is {match[2]}")
            continue
        open_states = {"created", "considered"} if "/reviews/" in name else {"pending", "in_progress", "deferred"}
        if (fields.get("state") in open_states) != (match[1] == "active"):
            problems.append(f"{name}: state {fields.get('state')!r} does not belong under {match[1]}/")
    return problems


def instruction_problems(root: Path, changed: list[str]) -> list[str]:
    if not {"AGENTS.md", "CLAUDE.md"} & set(changed):
        return []
    blocks = [MANAGED.search((root / name).read_text(encoding="utf-8")) for name in ("AGENTS.md", "CLAUDE.md")]
    if not all(blocks) or blocks[0][0] != blocks[1][0]:
        return ["AGENTS.md and CLAUDE.md must carry the same ag:managed block"]
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="the ref the change is compared with; without it only the generated pages are checked")
    args = parser.parse_args(argv)
    failed = [script for script in GENERATORS
              if subprocess.run([sys.executable, str(ROOT / "tools/docs" / script), "--check"], cwd=ROOT).returncode]
    problems = [f"{script} --check failed" for script in failed]
    if args.base:
        changed = changed_files(ROOT, args.base)
        problems += event_problems(ROOT, changed) + planning_problems(ROOT, changed) + instruction_problems(ROOT, changed)
    for problem in problems:
        print(f"docs-checks: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
