---
id: RSC22
order: 0
plan: run-serving-configuration
state: completed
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

Missing or empty file: bc-serve writes `stock: {default_mode: observe}` and `default: {extends: stock}` and says so; a new file never replaces one that appeared meanwhile. A file that has profiles but no `default` gets the entry added (and `stock` if absent) without losing the user's content or comments; if that cannot be done safely, warn, run stock and print the lines to add.

A profile: optional `extends: NAME`, optional `default_mode`, optional `rules`. Rules are matched by (role, arch); child settings override key by key; null removes an inherited setting; unmatched child rules are added. Chains are allowed. A missing parent or selected profile, or a loop, is a clear error before any power write. No profile name is special.

Selection: shipped configs name no profile and get `default`; x-bigcherry.power.profile or --set selects another.

Unapproved cards: an apply profile whose only obstacle is a missing qualification receipt starts with no power write and one warning naming the cards and the approval command.

Write guards: probe ranges, gfx1100 voltage/clock pairing, receipts, the work root's power owner lock, unresolved journals, readback and restore. The release reads no platform GPU lease. Owner 2026-11-30: one server runs at a time, so no per-card claim or busy-card check; the rule (one power-changing server per host, its cards not shared) is documented, not enforced.

Approval: `bc-serve power-approve CONFIG --work-root DIR --model-root DIR` applies, reads back and restores, leaving receipts; it says this does not show stability under load.

The repository's efficient settings are an example file that is not loaded. Adoption: write the machine file with stock, efficient and default extending efficient; the platform launcher (in the container image) must stop defaulting to efficient.

## Code Samples & Guidance



## Files



## Validation

serving tests 41/41 and the hardware and release tool tests pass; real starts from the installed release: host default efficient applied and restored; empty work root creates the file and starts at stock; power-approve built and card-free tested (not yet run on cards).

## Effort & Risk

A user-editable file controls voltage and clocks, so the write guards must stay. Nothing stops or detects another job sharing the cards. The cause of the 2026-11-30 hang is open; approval is not a stability statement.

## Standards



## Acceptance Criteria

No power profile data is compiled into bc-serve (done). A fresh work root gets the file and starts at stock (checked on cards). `default` can extend any profile and override single settings (card-free tests). Unapproved cards never fail a start or get a write (card-free tests). This host keeps its chosen default (efficient) in its own file across release upgrades (checked across 2030.12.4 to 2031.1.0).

## Notes

2026-11-30 steps 1-2 implemented (bigcherry-2, finished by the lead). Card-free checks with the real engine parser: explain admits a work root without a file and one holding the example file; a profile loop is refused naming the loop; explain writes nothing. The write path (creation, added default) is covered with a fake converter; no real serving start yet. The selected profile's content is part of the stored measurement's input digest, not its key. All profiles in the file are checked, so one broken unused profile blocks starts. Remaining: power approve command (and whether power-site.yaml's per-card settings move into the same file, recommended); adoption on this host (file with efficient and default extending it, required before a bc-model using the new release starts, because bc-model inserts efficient); the container's bc-model default. Found: `explain flashnext-4gpu` fails with a missing handoff.histogram key on the installed 2030.12.3 as well as on this change.

2026-11-30 owner: GPU leasing is an external platform feature, not part of the release. bc-serve no longer reads the agent-lease record; power writes rely on the work root's power owner lock, journals, receipts, probe ranges, readback and restore, and recovery on the lock plus idle cards. `bc-serve start` may now serve an applying config. BC_WORK_ROOT is no longer required: --work-root is used, and must match BC_WORK_ROOT where the host sets it. The platform wraps runs in its own lease. Added `bc-serve power-approve CONFIG` (step 3). This supersedes the RSC24 note of the same day about the lease. Not yet built or tested at the time of this note.

2026-11-30 closed by the lead on the owner's direction ('use efficient, and unless there's more power work close it out'). Delivered: #1896 (external power-profiles.yaml with extends and overrides, a default profile, creation when missing, stock-with-warning for unapproved cards, bc-serve power-approve, no platform lease in the release), review fixes, card types read at run time (#1905, part of RSC23). Checked on cards from the installed release: (1) the host default profile is efficient (default extends efficient in the bc-model work root): a start applied it on the three engine cards and restored the stock values at stop; (2) a start from an EMPTY work root created power-profiles.yaml (stock, and default extending it), logged the chain and wrote nothing to the cards, and answered a canary; (3) decode speed at efficient and at stock power is level for short prompts (130 tokens/s single client, about 400 in total for four clients). Owner decisions kept: no per-card claim or busy-card check (one power-changing server per host, documented), per-card power settings stay and move into power-profiles.yaml (RSC23, replacing power-site.yaml), and efficient is this host's default. Handed over: the container's bc-model must stop choosing efficient itself (container owner, requested). PWR15(b) (refuse a start while a power recovery is unfinished) is bigcherry-2's under PWR15.

## Change Log

- 2026-11-29T22:54:36.007528+00:00 (created-by): Created by agent
- 2026-11-29T22:55:13.276603+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-11-29T22:55:32.897096+00:00 (state-transition): State: pending → in_progress
- 2026-11-29T23:18:00.548742+00:00 (updated-by): Updated: section:notes
- 2026-11-29T23:25:19.271209+00:00 (updated-by): Updated: section:notes
- 2026-11-30T00:13:12.622750+00:00 (updated-by): Updated: section:detailed_solution, section:effort_risk
- 2026-11-30T00:17:22.833140+00:00 (updated-by): Updated: section:detailed_solution, section:effort_risk
- 2026-11-30T03:32:18.598126+00:00 (updated-by): Updated: section:validation, section:acceptance_criteria, section:notes
- 2026-11-30T03:32:31.952543+00:00 (state-transition): State: in_progress → completed
