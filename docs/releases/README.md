# Release documentation

Human-facing release documentation lives here:

- `events/` holds one file for each recorded change, named by the SHA-256 of its event id. A file is written once. Two
  branches that record different changes touch different files.
- `CURRENT_RELEASE_LEDGER.ndjson` is the frozen baseline: the changes recorded before `events/` existed. Nothing writes
  it, and it is not rewritten. Some of its oldest rows have no event id; the reader gives each one a fixed id made from
  its line (`legacy-line-…`).
- `PLATFORM_CHANGELOG.md` is the platform release changelog.
- `notes/` contains release notes.

## Reading the history

Neither store is the history alone. Read both with the ledger component's reader
(`audiagentic.components.ledger.current_events`, used by the Ledger MCP tools): `reconcile` returns every event once,
from a working tree or from any git ref. The same event in both stores counts once. Two different contents under one
event id are an error, not a choice. Do not write a second reader, and do not regenerate either store from the other.

An event is never edited to fix what it says. Record a new event that names the one it corrects.

`status` says what the event was when recorded: a new event is always `unreleased`. The ledger's archive step, which
copies events to a `LEDGER.ndjson` with a `release-id`, has not been run in this repository, so `status` does not say
whether a change is in a published release. Use the release's tag and notes for that.

`config/release.toml` still names the baseline file for llama.cpp's release notes. llama.cpp is deprecated, and Radiance
notes do not read the ledger.

Machine-readable per-pin compatibility records, patch-rebase reports, and
pin-transition state live separately under root `releases/` because they are
consumed and mutated by BigCherry tooling. Do not duplicate those records here.
