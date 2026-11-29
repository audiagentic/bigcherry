---
id: RSC22
order: 0
plan: run-serving-configuration
state: in_progress
created-at: '2026-11-29T22:54:36.007528+00:00'
breadth: ''
skill: ''
created-by: agent
work: M
priority: P0
---

# Power profiles as external YAML: extends, overrides, a default profile, and a first start that never fails for lack of approval

## Description

Owner direction 2026-11-30: nothing hardcoded; YAML, as the engine uses. Power profiles are external files. A profile may extend another and override individual settings. `default` is an ordinary profile and is the one loaded when nothing else is named. If the file or the default profile does not exist, create one with a `stock` profile and `default` pointing to it.

Today engines/radiance/power-profiles.yaml is compiled into bc-serve, `stock` is special-cased by name, shipped configs name `efficient`, and a start on cards without a qualification receipt is refused, so a fresh install is expected to fail to start (from code and docs; not run on a fresh machine).

## Steps

1. Loader, extends/override resolution, file creation; delete the embedded copy and name special cases; card-free tests. 2. Selection of `default`, shipped configs and docs, stock-with-warning for unapproved cards. 3. power approve command. 4. Adoption on this host; container bc-model change.

## Detailed Solution & Technical Design

One file: <work-root>/power-profiles.yaml, read at run time through the engine's YAML parser. Nothing compiled in; no search list. Without --work-root there is no file: stock, nothing created.

Missing or empty file: bc-serve writes `stock: {default_mode: observe}` and `default: {extends: stock}`, atomically, and says so. A file that has profiles but no `default` gets the `default` entry added (and `stock` if absent) without losing the user's content or comments; if that cannot be done safely, warn, run stock and print the lines to add.

A profile: optional `extends: NAME`, optional `default_mode`, optional `rules`. Rules are matched to the parent's by (role, arch); child settings override key by key; a key set to null removes the inherited setting; unmatched child rules are added. Chains are allowed. A missing parent or selected profile, or a loop, is a clear error before any power write. No profile name is special in the resolver: a profile with no settings writes nothing.

Selection: configs name no profile (shipped configs drop it) and get `default`; x-bigcherry.power.profile in a config or --set for one start still selects another. The start log shows the chain and the effective settings, e.g. default -> efficient -> stock.

Unapproved cards: an apply profile whose only obstacle is a missing qualification receipt starts with NO power write and one warning naming the cards and the approval command. Every other guard is unchanged: probe ranges, gfx1100 voltage/clock pairing, lease, unresolved journal, readback and restore.

Approval: a bc-serve command (power approve [PROFILE]) that, under the GPU lease, applies, reads back and restores and so writes the receipts. It states that this does not show the settings are stable under load. It replaces the need to know the lab flags.

The repository's efficient settings become an example file that is not loaded; release content stays C++ and data. Python readers of the compiled-in file take a path or are removed (no shims). This host: write the machine file with stock, efficient and default extending efficient (owner's standing base), at adoption. bc-model lives in the container image: it must stop defaulting to efficient (request to the container owner after the release).

## Code Samples & Guidance



## Files



## Validation

Card-free tests: creation from nothing; existing content preserved; override, null removal, chains, loops, unknown names (no write); unapproved cards start without a write and warn; approved cards apply; other guards still refuse. A start from an empty work root. One short approved apply/restore on cards at adoption.

## Effort & Risk

A user-editable file controls voltage and clocks: the existing probe-range, pairing, receipt, readback and restore guards must stay. The cause of the 2026-11-30 hang is open; approval is not a stability statement.

## Standards



## Acceptance Criteria

No power profile data is compiled into bc-serve. A fresh work root gets the file and starts at stock. `default` can extend any profile and override single settings. Unapproved cards never fail a start or get a write. This host keeps its chosen default across release upgrades.

## Notes

2026-11-30 steps 1-2 implemented (bigcherry-2, finished by the lead). Card-free checks with the real engine parser: explain admits a work root without a file and one holding the example file; a profile loop is refused naming the loop; explain writes nothing. The write path (creation, added default) is covered with a fake converter; no real serving start yet. The selected profile's content is part of the stored measurement's input digest, not its key. All profiles in the file are checked, so one broken unused profile blocks starts. Remaining: power approve command (and whether power-site.yaml's per-card settings move into the same file, recommended); adoption on this host (file with efficient and default extending it, required before a bc-model using the new release starts, because bc-model inserts efficient); the container's bc-model default. Found: `explain flashnext-4gpu` fails with a missing handoff.histogram key on the installed 2030.12.3 as well as on this change.

2026-11-30 owner: GPU leasing is an external platform feature, not part of the release. bc-serve no longer reads the agent-lease record; power writes rely on the work root's power owner lock, journals, receipts, probe ranges, readback and restore, and recovery on the lock plus idle cards. `bc-serve start` may now serve an applying config. BC_WORK_ROOT is no longer required: --work-root is used, and must match BC_WORK_ROOT where the host sets it. The platform wraps runs in its own lease. Added `bc-serve power-approve CONFIG` (step 3). This supersedes the RSC24 note of the same day about the lease. Not yet built or tested at the time of this note.

## Change Log

- 2026-11-29T22:54:36.007528+00:00 (created-by): Created by agent
- 2026-11-29T22:55:13.276603+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-11-29T22:55:32.897096+00:00 (state-transition): State: pending → in_progress
- 2026-11-29T23:18:00.548742+00:00 (updated-by): Updated: section:notes
- 2026-11-29T23:25:19.271209+00:00 (updated-by): Updated: section:notes
