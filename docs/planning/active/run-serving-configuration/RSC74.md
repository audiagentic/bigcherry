---
id: RSC74
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-12-30T09:08:36.535178+00:00'
breadth: ''
skill: advanced
created-by: agent
work: M
priority: P0
---

# Enforce Radiance input contracts and agree cache replacement behavior

## Description

Check the live serving paths against the pinned ABI before changing them. Keep accepted models, layouts and cache capacity stable. Start alongside BU11.

## Steps

1. [ ] R-1 and R-5. Verify actual ABI widths, supported geometry and upstream checks. Use checked range and size calculations at file and tile boundaries. Preserve valid round trips. The review's 32-bit plane example is incorrect for this pin.
2. [ ] R-2. Compare mailbox diagnostics with the existing full structural validator. Retain the minimum header check and report unavailable diagnostics if the mapping cannot be validated. Record which calls are reachable.
3. [ ] R-4. Apply the same positive, ascending and count rules in native settings, effective v2 configuration and P1 production. Preserve auto selection. Never silently drop a threshold.
4. [ ] T-6. Compare the Python calibration verdict with native live_policy requirements using shared fixtures. Separate serving validity from whether a platform record can be exported.
5. [ ] R-3. Document when reclaiming an owned cache increases retained context. Compare normal and space-limited failures in temporary storage. Refer any change of preservation versus capacity policy to the owner.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

Under `engines/radiance/components/` see `serving/{experts.h,session.cpp,serving.cpp,live_policy.cpp,v2/}`, `kernel-shared/mailbox/`, `moe-remote/worker_footprint.h`, `libr3d-bc/moe/`, `kv-cache/save_view.cpp`. Also `tools/bigcherry/core/calibration_records.py`.

## Validation

Use the card-free component harness. Cover legal boundaries and invalid inputs, complete and unavailable diagnostics, auto and one through five thresholds, tile round trips and calibration parity. Verify normal failed replacement preserves the old fixture. Keep real cache files untouched.

## Effort & Risk



## Standards



## Acceptance Criteria

Focused tests demonstrate rejection before invalid use, consistent decisions across readers and identical results for valid fixtures. Record the disposition of each conditional finding and the existing reclaim guarantee.

## Notes

Reviewed at 6203e30c6. RSC44 already qualified overlap. No change to the production layouts or repeat of the model benchmark is part of this item.

## Change Log

- 2026-12-30T09:08:36.535178+00:00 (created-by): Created by agent
