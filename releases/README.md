# Release state

This directory is the tracked, machine-readable release-state store consumed by
BigCherry tooling. It is not a documentation archive.

- `<pin>.json` records per-upstream-revision compatibility/validation state.
- `index.json` indexes release records.
- `*-patches.md` are generated patch-composition snapshots for a release.
- `patch-rebase.json` is the current pin-bump compatibility report used by
  the rebase/apply workflow.
- `pin-transition.json`, when present, is the tracked declaration that a pin
  transition is in progress.
- `evidence/` contains small release-specific evidence that release state
  directly references.

Human-facing release notes, audit summaries, check-in guidance, and the release
ledger live under `docs/releases/`. Large build/run outputs belong under
ignored `artifacts/`, not here.

Do not move or delete historical release records merely because their pin is no
longer current: `tools/bigcherry/release/records.py` treats this directory as
the canonical release compatibility history.

## Snapshot links and provenance

A `*-patches.md` snapshot records the BigCherry and upstream revisions it was made from. Links in a snapshot generated
after 3 January 2027 resolve from this directory. Older snapshots copied each patch summary's links unchanged, so their
relative links do not resolve; read them from the patch directory at the recorded revision. They are not rewritten.

Checked on 3 January 2027, for the 19 Radiance snapshots:

- Unresolved provenance: `v1.14.0-patches.md` records BigCherry revision `be4d1604b`, which is in neither the
  repository nor GitHub. Do not substitute another revision for it.
- The other 18 revisions are on GitHub. Most are pull-request commits that a squash merge left off `main`.
- `v1.7.0` to `v1.9.0` and `v2.10.1` have no `bc-radiance-*` release tag.
