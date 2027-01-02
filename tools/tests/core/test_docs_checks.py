"""The checks a documentation-only change gets (BU11): each finds what it is for, and only in what the change touches."""

from __future__ import annotations

import importlib.util
import json

from bigcherry.core.paths import REPO_ROOT

SPEC = importlib.util.spec_from_file_location("docs_checks", REPO_ROOT / ".github/scripts/docs_checks.py")
checks = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checks)


def _write(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return name


def test_a_repeated_event_id_is_reported_only_for_the_change_that_adds_it(tmp_path):
    a, b, c = (_write(tmp_path, f"docs/releases/events/{n}.json", json.dumps({"event-id": e}))
               for n, e in (("a", "x"), ("b", "x"), ("c", "y")))
    assert checks.event_problems(tmp_path, [c]) == []
    assert len(checks.event_problems(tmp_path, [b])) == 1
    _write(tmp_path, a, "not json")
    assert checks.event_problems(tmp_path, [c]) == []
    assert "not a JSON object" in checks.event_problems(tmp_path, [a])[0]


def test_a_touched_planning_item_must_name_itself_and_sit_with_its_state(tmp_path):
    item = lambda ident, state: f"---\nid: {ident}\nstate: {state}\n---\n"
    good = _write(tmp_path, "docs/planning/active/g/AB1.md", item("AB1", "pending"))
    moved = _write(tmp_path, "docs/planning/completed/g/AB2.md", item("AB2", "pending"))
    named = _write(tmp_path, "docs/planning/active/g/AB3.md", item("AB4", "pending"))
    review = _write(tmp_path, "docs/planning/completed/g/reviews/AB1/RV2.md", item("RV2", "closed"))
    assert checks.planning_problems(tmp_path, [good, review]) == []
    assert len(checks.planning_problems(tmp_path, [moved, named])) == 2


def test_instruction_blocks_must_match_when_one_is_touched(tmp_path):
    block = "<!-- ag:managed:begin -->\n{}\n<!-- ag:managed:end -->\n"
    _write(tmp_path, "AGENTS.md", block.format("one"))
    _write(tmp_path, "CLAUDE.md", block.format("two"))
    assert checks.instruction_problems(tmp_path, ["docs/x.md"]) == []
    assert checks.instruction_problems(tmp_path, ["CLAUDE.md"])
