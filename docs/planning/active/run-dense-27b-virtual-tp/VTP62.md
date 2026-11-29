---
id: VTP62
order: 0
plan: run-dense-27b-virtual-tp
state: pending
created-at: '2026-11-29T04:14:59.456837+00:00'
breadth: ''
skill: ''
created-by: agent
work: S
priority: P2
---

# GDN out-projection prefetch: replace the two fixed values and explain the 6-stream output difference

## Description

Left open when VTP51 closed NO-GO (docs/evidence/2026-11-29-vtp51-derived-prefetch-limit). The four-sequence limit and the 8 MiB read size are still fixed values. A cache-capacity quotient does not predict where the read stops paying, and only 8 MiB was measured. In the rejected arms with drafting off, two 6-stream outputs differed from both controls although the change only moved a prefetch; the cause was not examined.

## Steps



## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation



## Effort & Risk



## Standards



## Acceptance Criteria

Each fixed value is derived from the runtime environment with no reproducible slowdown in same-day mirrored pairs, or a measured record says why it cannot be; the output difference is explained or shown to occur without the change.

## Notes



## Change Log

- 2026-11-29T04:14:59.456837+00:00 (created-by): Created by agent
- 2026-11-29T04:15:09.400238+00:00 (updated-by): Updated: section:description, section:acceptance_criteria
