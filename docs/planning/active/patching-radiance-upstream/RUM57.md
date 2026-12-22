---
id: RUM57
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-19T15:16:19.428526+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P1
work: M
---

# Fix the helper stop after forced expert moves and explain the output drift

## Description

(The output difference after moves is in Notes; it is not yet shown to be a fault.) A Flash-Next helper process stops on the shared fault flag during the fifth forced expert swap (four commit); the other helpers follow. Seen on the four-card set, both XTX-to-XTX and XTX-to-6900XT, on the build before the RUM54 effect-gate fix and on it, so the fault is older than that fix. Installed releases do not move experts by live policy; the RUM54 fix would make moves happen, so this must be understood before that fix is served. Root cause not established.

## Steps

1. Reproduce: bc-serve quality flashnext-4gpu with --lab-experiment holding auto_swap a_layer 0 a_expert 1, repeat 24, pace_requests 16; helper0 stops at transaction 5 (request_stop, worker_lanes.h:185 on the earlier build). 2. Find which check raises the fault and why the fifth transaction differs. 3. Fix, and add the case to the card-free session tests if the fake engine can express it.

Merged from RUM54 (2026-12-22 (AEDT)), to do after the helper stop is fixed: reapply the lane-signal work (PR #3228, head 70eaaed2a, kept by GitHub as refs/pull/3228/head; the local branch is gone) and exercise a kept or reverted gate verdict and reply identity across a move. The other option, removing the effect stage, is designed in RUM54:

1. Define how calibration decides it is settled without the effect stage (quiet windows on measured placement signals only), as a short design note.
2. Remove LaneServiceSource, SharedTailServiceSource, the effect gate and their settings; rewrite the policy tests to the remaining behaviour.
3. Remove the registry fields (effect_gate, effect_window_samples, effect_revert_ttl_ns, effect_min_quiet_windows, effect_noise_multiplier_milli, effect_windows), the two derived quantities and the calibration record kind. Migrate stored calibration records with a one-off converter that keeps measured values and re-keys identity: no legacy reader, no re-measure.
4. Regenerate schema and docs.
5. Prove with unit tests, derive goldens and one card reply check.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

The repro commits all 24 swaps with no helper stop, and replies match the no-move run where numerics allow (KLD comparison).

Merged from RUM54: Policy and calibration unit tests pass; stored production calibration records migrate and still apply without re-measuring; a flashnext-4gpu card reply check is identical to main.

## Effort & Risk



## Standards



## Acceptance Criteria

No helper stops under repeated forced or policy moves on the four-card set.

Merged from RUM54: No code path reads a lane service or effect signal. The removed settings and quantities are gone from registry, schema and docs. Stored calibrations are migrated, not invalidated. Serving never refuses on a record.

## Notes

2026-12-20/21 measurements (four-card Flash-Next, rad-kld-corpus-4, 8240 positions, reference recorded on the same layout with no moves; control KL mean 1.25e-7, top1 100%). Four forced XTX-to-XTX swaps committed, none aborted: KL mean 0.0455, p99 0.534, max 3.59, top1 91.7%. XTX-to-6900XT swaps: mean 0.0433, p99 0.54, top1 91.7%. Same figures on the build before the RUM54 effect-gate fix. Schedule: --lab-experiment auto_swap a_layer 0 a_expert 1, repeat 4, pace_requests 16; with repeat 24 helper0 stops at the fifth transaction.

The KL figures do not show that moved experts are computed wrongly. A run with no moves and a different static placement (XTX helper budget 22000 MiB, which also shifts experts to the engine) scores mean 0.066, top1 88.5%: on this model a change in arithmetic redraws expert choices (VTP44), so plain KL cannot judge a move.

Checked after swapping two expert pairs and swapping them back: a re-uploaded expert's encoded planes equal the ones built at startup and arrive on the card intact; the placement digest equals the starting one; the engine's resident experts equal the control's. The lab schedule with no swap committed matches the control exactly, and telling Radiance that the host wrote device memory changes nothing. Still unexplained: documents processed after the swap back differ from the control (mean 0.04 to 0.065) though placement and bytes are restored. Not established whether all commits had landed before those documents (the four documents are 8240 positions in about five engine steps), so next: time the commits against the steps, or compare with the expert route replayed.

2026-12-22 (AEDT): RUM54 merged into this item. Its design (completed/patching-radiance-upstream/RUM54.md) records that a fresh calibration cannot reach planner-ready on main until one of the two options lands.

## Change Log

- 2026-12-19T15:16:19.428526+00:00 (created-by): Created by agent
- 2026-12-19T15:16:29.417354+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-19T15:36:56.826886+00:00 (updated-by): Updated: section:title, section:notes
- 2026-12-21T23:31:11.131702+00:00 (updated-by): Updated: section:steps, section:validation, section:acceptance_criteria, section:notes
