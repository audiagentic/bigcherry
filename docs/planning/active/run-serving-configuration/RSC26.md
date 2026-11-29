---
id: RSC26
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-11-29T23:35:27.767892+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P1
---

# RAM offload and restore of conversation KV on mixed cards, including RDNA2, verified and safe to enable

## Description

Owner 2026-11-30: fix RAM offload for mixed card types and keep RDNA2 (gfx1030) in mind. Not part of the 2.3 close or the next bump. State: upstream 2.3.0 turns the host and disk KV tiers off on the mixed gfx1100 + gfx1201 config; rad0076 (experimental) resolves the copy kernels per rank's card and gave real restores; one GPU hang with the tier on beside a decoding request (efficient power), cause open; one later reply differed at an equal cached count; no block checksum has run (docs/evidence/2026-11-30-rsc21-tier-restore). v2.4.1's tierexec.cpp has the same lookup lines at 55-56.

RDNA2: archs.toml allows gfx1030 as a helper only, served by libr2. A search of upstream v2.3.0 library sources found gather_rows/scatter_rows (the tier copy ops) in libr3d, libr4d, libhalo, libavx and libref, and no libr2 match. A gfx1030 rank that holds conversation KV would therefore need those two kernels plus every other engine-rank kernel and TP support; whether the tier is needed at all for a helper depends on whether a helper ever holds conversation KV (to be confirmed).

## Steps

1. Configurable verification that restored blocks equal the originals, reachable through bc-serve. 2. Short-timer, small-context restore test per supported rank layout. 3. Explain the reply difference. 4. Hang investigation: needs the owner's approval before any reproduction. 5. RDNA2: confirm what KV a gfx1030 card holds in each layout; test restore with the gfx1030 helper active (Flash-Next); assess gfx1030 gather/scatter and what an engine-rank role would need, as a separate decision. 6. A rank without a copy kernel turns the tier off and says which card and why.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Block comparison on every restore in tests; repeated restores per layout, including one with the gfx1030 helper active; no unexplained reply difference.

## Effort & Risk

Tests with the tier on can hang the GPUs.

## Standards



## Acceptance Criteria

Per supported card combination: restored data verified equal, tier disabled with a stated reason where unsupported, hang resolved or shown independent. RDNA2's role in RAM offload is stated from tests, not assumed.

## Notes

2026-11-30 owner approved, to the lead, the proposed first hang round: up to three runs of the setup that hung (experimental lane with rad0076, host tier on, efficient power, long prompts beside a decoding request), about 20 minutes each, stop at the first hang, save logs and check recovery, report and ask again before any other run. To run after the current 2.3 GPU work. Start time and whether someone can restart the host were not stated in the approval.

2026-11-30 owner: RDNA2 can move to the next bump. It is now RSC28; step 5 and the RDNA2 parts of validation and acceptance are not part of this item. This release makes no claim for RAM offload on layouts that include a gfx1030 card. The design must not rule gfx1030 out: copy kernels stay resolved per rank's card, and a rank without one turns the tier off and says why (step 6, which stays).

## Change Log

- 2026-11-29T23:35:27.767892+00:00 (created-by): Created by agent
- 2026-11-29T23:35:41.178335+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-11-29T23:37:36.905950+00:00 (updated-by): Updated: section:notes
- 2026-11-29T23:57:53.470452+00:00 (updated-by): Updated: section:notes
