---
id: RUM46
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-08T10:32:17.715423+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-2
priority: P3
work: M
---

# Make the own-row hardware check mandatory on a pin bump, and check moved quantiser and transform rows against libref

## Description

Follow-up to RCS29, not a blocker for the libr3 removal (team lead, 2026-12-08). Two gaps remain in how libr3d-bc's moved rows are qualified after a radiance pin bump:

1. The `[[hardware-check]]` entries run only under `accept` / `pin-bump --accept`; `--accept` is optional, and `helper-ab` and `helper-kld` do not run them. Today the required step is documented (bump-radiance skill, the S14 checklist).
2. Once libr3 is gone the own-row compare runs reference-free, and rad-kbench has no recipe or fixture for `had_quant_act_fp8`, so a wrong quantiser scale there passes.

## Steps

- [ ] 1. Decide where the hardware check is mandatory (pin bump landing, helper qualification) and make that path fail without it.
- [ ] 2. Add a numeric check against libref for the moved quantiser and transform rows, starting with `had_quant_act_fp8`.
- [ ] 3. Show it fails on a plugin with a deliberately wrong scale.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Card run of the check on one gfx1100 card, passing on the current plugin and failing on the mutated one.

## Effort & Risk



## Standards



## Acceptance Criteria

A pin bump cannot qualify the libr3d-bc rows without the check having run, and a wrong quantiser scale fails it.

## Notes

## Change Log

- 2026-12-08T10:32:17.715423+00:00 (created-by): Created by bigcherry-2
