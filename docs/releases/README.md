# Release documentation

Human-facing release documentation lives here:

- `CURRENT_RELEASE_LEDGER.ndjson` is the tracked release/change ledger; `events/` holds one file per recorded change.
- `PLATFORM_CHANGELOG.md` is the platform release changelog.
- `notes/` contains release notes.

Machine-readable per-pin compatibility records, patch-rebase reports, and
pin-transition state live separately under root `releases/` because they are
consumed and mutated by BigCherry tooling. Do not duplicate those records here.
