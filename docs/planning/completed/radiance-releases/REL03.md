---
id: REL03
order: 0
plan: radiance-releases
state: superseded
created-at: '2026-11-30T16:00:08.616218+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P2
work: S
---

# Bump tooling gaps from 2.4: CI refuses a pin without its release record; pin-release waits for the release PR

## Description

Two failures of the 2.4.1 release that documentation alone does not prevent. (1) A hand-ported pin move merged without releases/<tag>.json because no CI check requires a release record for the pinned revision; pin-release stopped only after the merge. (2) pin-release's release phase met release-please's own PR before its checks finished: it first failed to open a PR that already existed, then tried to merge one the branch policy still blocked, so it had to be rerun by hand twice.

(3) Added 2026-12-01: CI runs none of the pinned-source Radiance patch tests (29 files): the patch validation stage names its modules and prepares only the llama.cpp checkout, so a stale expectation stayed on main after the 2.4.1 port. Add a CI step with a checkout at the pinned Radiance commit that runs them, and treat a skip for a missing checkout there as a failure.

## Steps

1. A card-free test: for an engine with a release line, releases/index.json holds a record whose revision is the pinned commit (allow the declared mid-bump state only while pin-bump is running on its branch); it must fail on a pin move without a record. 2. In the pin-release release phase, reuse an existing release PR (including one created between the lookup and the create) and wait for its required checks to finish before merging, with a bounded wait that stops with the failing check's name. 3. Remove the matching workaround text from the bump-radiance skill.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Tests that fail on the old behaviour: a tree whose pin has no record; a release phase with an already-existing PR and pending checks.

## Effort & Risk



## Standards



## Acceptance Criteria

A pin move without its release record cannot merge, and pin-release completes in one run when release-please opens the release PR itself.

## Notes

2026-12-18: superseded by RUM52; applicable distinct acceptance retained, no implementation pass claimed.

## Change Log

- 2026-11-30T16:00:08.616218+00:00 (created-by): Created by agent
- 2026-11-30T16:00:24.700193+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-11-30T16:56:09.884253+00:00 (updated-by): Updated: section:description
- 2026-12-18T08:46:55.190617+00:00 (updated-by): Updated: section:notes
- 2026-12-18T08:47:00.391472+00:00 (state-transition): State: pending → superseded
