---
id: RUM52
order: 0
plan: patching-radiance-upstream
state: superseded
created-at: '2026-12-17T20:50:25.221536+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-1
work: L
priority: P1
---

# Bump readiness: fewer, larger patch anchors per engine-core cluster, upstream-general pieces prepared, pin-triage suggests repairs

## Description

A bump to v2.10.1 (two upstream commits, 538 files) shows what each bump costs: pin-triage reports 64 of 66 managed patches anchored in files upstream changed, ABI 50 to 51 on every component, and two drift failures in the libr3d-bc rewrite. The weight sits in a few engine-core clusters: KV cache and tier (rad0050-0054, 0076-0086, 12-18 changed anchors each), expert route record and replay (rad0044), MoE remote handoff (rad0002, 0004), TP ownership and pipelined prefill (rad0016-0027). Each is many small anchored edits in the same files, so one upstream release breaks them together. This item shrinks that cost without changing behaviour.

## Steps

- Per cluster, count anchors per file and per patch from pin-triage; rank by anchors changed in the last three upstream releases.
- Merge each cluster's patches into one patch per area with fewer, larger anchors (same resulting source bytes; prove by composed-tree equality before and after).
- Mark pieces that are upstream-general (for example stream keep-alive, parts of KV tier handling); prepare upstream PR text in our own words; nothing goes upstream without telling the owner first.
- pin-triage: for each failing anchor print the closest upstream text and a proposed find/replace, and re-check it against the new source, so the first drift pass takes minutes.
- Fold the libr3d-bc rewrite residue into RUM42 and RUM32 where they already cover it; list what remains.
- Review plans and git hooks for overlap and dead entries (GPT review input); simplify.

Preserve MEN24 exact stage/build identity and invalidation; avoid duplicate builds, measure phase/cache timings and compare two real Radiance bumps with resume/rollback and qualified receipts. Preserve REL03 CI pin/release-record consistency, release-please existing PR/check handling, pinned-source patch tests. No skipped/unverified proof; unchanged source reuse only with exact identity.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation



## Effort & Risk



## Standards



## Acceptance Criteria

MEN24 and REL03 historical acceptance and validation apply for current Radiance releases; retain clean software-path timing target separately from hardware gates. Pin without release record cannot merge; pin-release handles existing release PR/checks without manual reruns. RUM53 controls the actual 2.10.1 bump.

## Notes

2026-12-18: single bump tooling owner. Historical MEN24/REL03 plans remain authoritative references for inherited detailed gates; obsolete engine lanes and retired components excluded.

2026-12-22 (AEDT) folded into RUM60 (lead's decision): its open steps and acceptance points are there. The libr3d-bc rewrite residue belongs to bigcherry-2's kernel-layout plan.

## Change Log

- 2026-12-17T20:50:25.221536+00:00 (created-by): Created by bigcherry-1

## Reviews

- RV9832
- 2026-12-18T08:46:24.862090+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria, section:notes
- 2026-12-22T02:20:53.364213+00:00 (updated-by): Updated: section:notes
- 2026-12-22T02:20:59.214538+00:00 (state-transition): State: pending → superseded
