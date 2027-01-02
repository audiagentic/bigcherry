---
id: RSC74
order: 0
plan: run-serving-configuration
state: completed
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

1. [x] R-1 and R-5. Verify actual ABI widths, supported geometry and upstream checks. Use checked range and size calculations at file and tile boundaries. Preserve valid round trips. The review's 32-bit plane example is incorrect for this pin.
2. [x] R-2. Compare mailbox diagnostics with the existing full structural validator. Retain the minimum header check and report unavailable diagnostics if the mapping cannot be validated. Record which calls are reachable.
3. [x] R-4. Apply the same positive, ascending and count rules in native settings, effective v2 configuration and P1 production. Preserve auto selection. Never silently drop a threshold.
4. [x] T-6. Compare the Python calibration verdict with native live_policy requirements using shared fixtures. Separate serving validity from whether a platform record can be exported.
5. [x] R-3. Document when reclaiming an owned cache increases retained context. Compare normal and space-limited failures in temporary storage. Refer any change of preservation versus capacity policy to the owner.
6. [x] Check init suggestions against installed release compatibility, configured directories, detected cards and model availability. Explain unknown development builds. Preserve explicit lab directory selection and the meaning of packed as preset metadata. Keep output names local to the work-root configs directory and retain existing-file refusal.
7. [x] Reconcile the 20% host reserve described as proposed with the effective contract. Record the owner decision or leave it open. Document measured kernel defaults separately from experimental status. Any change to memory or kernel defaults needs separate qualification.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

Under `engines/radiance/components/` see `serving/{experts.h,session.cpp,serving.cpp,live_policy.cpp,v2/}`, `kernel-shared/mailbox/`, `moe-remote/worker_footprint.h`, `libr3d-bc/moe/`, `kv-cache/save_view.cpp`. Also `tools/bigcherry/core/calibration_records.py`.

`serving/{config_init,config_loader,main}.cpp`, `serving/contract/serving.toml`, native admission tests and component settings.

## Validation

Use the card-free component harness. Cover legal boundaries and invalid inputs, complete and unavailable diagnostics, auto and one through five thresholds, tile round trips and calibration parity. Verify normal failed replacement preserves the old fixture. Keep real cache files untouched.

Use fake cards, temporary roots and releases below, at and above the minimum. Test production-only and explicit lab directories, output naming and existing files. Compare omitted and explicit settings without card starts.

3 January 2027, card-free: expert container, data files, manifest wire, config init and the seven session test parts pass; the mailbox and footprint tests pass; the calibration, cache-reclaim and tile-layout Python tests pass or run in the PR's CI. Mailbox diagnostics are reachable only from the session's mailbox read when a helper ends the engine. No card run and no real cache file touched.

## Effort & Risk



## Standards



## Acceptance Criteria

Focused tests demonstrate rejection before invalid use, consistent decisions across readers and identical results for valid fixtures. Record the disposition of each conditional finding and the existing reclaim guarantee.

Installed suggestions agree with the release floor. Init writes only a new local config. Preserve serving checks, current kernel selection and memory defaults in this change.

## Notes

Reviewed at 6203e30c6. RSC44 already qualified overlap. No change to the production layouts or repeat of the model benchmark is part of this item.

Dispositions, 3 January 2027 (AEDT):
- R-1 valid: table byte counts and plane_first + n_planes could wrap. Fixed in experts.h.
- R-5 valid as a bounds gap only: the tile layout now refuses dimensions past uint32 and a size past int64. Shipped shapes are far below.
- R-2 valid: diagnostics read requests after a coarse size check. They now run the full validator and say when the mailbox cannot be read. valid_self checks the mapped size before reading the header.
- R-4 valid: a fifth threshold was dropped silently. Refused now in the footprint code and the v2 manifest; auto is unchanged.
- T-6 valid: Python called rows current that serving refuses. Shared native rules and a name parity test added.
- R-3 kept as is: the old file is removed before writing only when that keeps more conversations; a failed write then leaves no cache. Documented in SETTINGS.md and tested. Keeping the old file instead (less capacity) is the owner's choice and stays unchanged.
- Init: min-release now applied on installed releases; other builds say it was not checked; --name must be a plain file name.
- Host reserve 20%: still marked proposed in serving.toml and in effect as the default. No owner confirmation is recorded; left open. No memory or kernel default changed.

## Change Log

- 2026-12-30T09:08:36.535178+00:00 (created-by): Created by agent

## Reviews

- RV9911
- 2026-12-30T11:47:11.667023+00:00 (updated-by): Updated: section:steps, section:files, section:validation, section:acceptance_criteria
- 2027-01-02T12:23:33.052126+00:00 (updated-by): Updated: section:steps, section:notes
- 2027-01-02T12:40:15.337559+00:00 (updated-by): Updated: section:validation
- 2027-01-02T12:40:15.473762+00:00 (state-transition): State: pending → completed
