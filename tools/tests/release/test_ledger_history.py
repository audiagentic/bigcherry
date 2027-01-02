"""The release history is a frozen baseline plus one file per event, read by the ledger component (BRL02)."""
import json
from pathlib import Path

import pytest

current_events = pytest.importorskip("audiagentic.components.ledger.current_events")

RELEASES = Path("docs/releases")


def event(event_id: str, summary: str = "s") -> dict:
    return {"event-id": event_id, "change-class": "docs", "files": ["a"], "status": "unreleased",
            "technical-summary": summary, "timestamp-utc": "2026-01-02T00:00:00Z", "user-summary-candidate": "u"}


def store(root: Path, baseline: list[str], files: list[dict]) -> Path:
    events = root / RELEASES / "events"
    events.mkdir(parents=True)
    (root / RELEASES / "CURRENT_RELEASE_LEDGER.ndjson").write_text("".join(row + "\n" for row in baseline))
    for item in files:
        (events / current_events.event_file_name(item["event-id"])).write_text(current_events.event_text(item))
    return root


def test_both_stores_are_read_and_an_event_in_both_counts_once(tmp_path):
    old = {key: value for key, value in event("x").items() if key != "event-id"}
    root = store(tmp_path, [json.dumps(event("chg_a")), json.dumps(event("chg_shared")), json.dumps(old)],
                 [event("chg_shared"), event("chg_b")])
    ids = [item["event-id"] for item in current_events.iter_events(root)]
    assert sorted(i for i in ids if not i.startswith("legacy-line-")) == ["chg_a", "chg_b", "chg_shared"]
    legacy = [i for i in ids if i.startswith("legacy-line-3-")]
    assert len(ids) == 4 and len(legacy) == 1
    assert [item["event-id"] for item in current_events.iter_events(root)] == ids


def test_two_contents_under_one_id_are_refused(tmp_path):
    root = store(tmp_path, [json.dumps(event("chg_a", "one"))], [event("chg_a", "two")])
    with pytest.raises(Exception, match="different content"):
        current_events.iter_events(root)


def test_reading_writes_nothing(tmp_path):
    root = store(tmp_path, [json.dumps(event("chg_a"))], [event("chg_b")])
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    current_events.reconcile(root)
    assert {path: path.read_bytes() for path in root.rglob("*") if path.is_file()} == before
