"""The release history is a frozen baseline plus one file per event, read by the ledger component (BRL02)."""
import json
import tempfile
import unittest
from pathlib import Path

try:
    from audiagentic.components.ledger import current_events
except ImportError:  # the ledger component is not installed on every runner
    current_events = None

RELEASES = Path("docs/releases")


def event(event_id: str, summary: str = "s") -> dict:
    return {"event-id": event_id, "change-class": "docs", "files": ["a"], "status": "unreleased",
            "technical-summary": summary, "timestamp-utc": "2026-01-02T00:00:00Z", "user-summary-candidate": "u"}


@unittest.skipIf(current_events is None, "the ledger component is not installed")
class LedgerHistoryTests(unittest.TestCase):
    def store(self, baseline: list[str], files: list[dict]) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        events = root / RELEASES / "events"
        events.mkdir(parents=True)
        (root / RELEASES / "CURRENT_RELEASE_LEDGER.ndjson").write_text("".join(row + "\n" for row in baseline))
        for item in files:
            (events / current_events.event_file_name(item["event-id"])).write_text(current_events.event_text(item))
        return root

    def test_both_stores_are_read_and_an_event_in_both_counts_once(self):
        old = {key: value for key, value in event("x").items() if key != "event-id"}
        root = self.store([json.dumps(event("chg_a")), json.dumps(event("chg_shared")), json.dumps(old)],
                          [event("chg_shared"), event("chg_b")])
        ids = [item["event-id"] for item in current_events.iter_events(root)]
        self.assertEqual(sorted(i for i in ids if not i.startswith("legacy-line-")), ["chg_a", "chg_b", "chg_shared"])
        self.assertEqual(len(ids), 4)
        self.assertEqual(len([i for i in ids if i.startswith("legacy-line-3-")]), 1)
        self.assertEqual([item["event-id"] for item in current_events.iter_events(root)], ids)

    def test_two_contents_under_one_id_are_refused(self):
        root = self.store([json.dumps(event("chg_a", "one"))], [event("chg_a", "two")])
        with self.assertRaisesRegex(Exception, "different content"):
            current_events.iter_events(root)

    def test_reading_writes_nothing(self):
        root = self.store([json.dumps(event("chg_a"))], [event("chg_b")])
        before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
        current_events.reconcile(root)
        self.assertEqual({path: path.read_bytes() for path in root.rglob("*") if path.is_file()}, before)
