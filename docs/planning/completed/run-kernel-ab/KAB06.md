---
id: KAB06
order: 0
plan: run-kernel-ab
state: deprecated
created-at: '2026-12-03T11:25:23.095828+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P1
work: M
---

# Add managed opt-in native fixture replay for the H13 W4 decode cell

## Description

Lead-approved managed opt-in native replay for the fixed H13 W4 gate/up cell. Implements the missing interface seams documented in KAB04 on the existing Radiance pin.

## Steps

- Use the managed Radiance patch and experiment owners to add the opt-in replay mode.
- Bind canonical input bytes and selected table planes through checked and timed replay.
- Export full checked BF16 output and prove rejection paths using host tests.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Verify managed patch composition on the pinned source. Run host fixture roundtrip and malformed/trailing byte, wrong permutation, wrong plane, unchecked output and changed timing input tests. Run full masked core and lab plus touched suites and docs/catalog guards before shipping.

## Effort & Risk



## Standards



## Acceptance Criteria

Existing replay is unchanged with the opt-in mode disabled. The fixed cell uses the same canonical bytes and selected W4 tables as the legacy reader. Checked output is complete, and frozen route and operand identities match checked and timed runs. Host tests demonstrate refusal of each mismatch. Native device acceptance remains on the H13 pilot.

## Notes

Independent finish underway after queue 71–73 terminal. RV4958 tracks source-audited integration corrections. Disposable composition at pin fe12b49a610b6b7f57f747a84369441a258fabe3; no heavy build, device, commit or push. Report saved after each step under ${WORK_ROOT}/coord-evidence/codex-kab06-native-fixture-bridge/report.md.

Independent finish implemented all four managed callsite seams and corrected worker route/RKB/policy/readback/immutability/publication defects. Final control: 226 host checks; actual RKB serialization, four-table layout invocation counting, host frozen/default timer behavior and composed source syntax pass. Six controlled behavioral source mutations detected against a passing control. Full masked core/lab/docs: 1163 pass, 18 skip, 435 subtests, two known KLD YAML failures. Full patch/release: 2118 pass, 65 skip, 404 subtests. Final package/docs: 29 pass, 6 subtests. Composition/idempotence and docs check pass; lint has no rad0096 warnings. Ledger event chg_20261203_200002_add-an-experimental-exact-inpu_7744 recorded and sync validated. KAB06 stays pending and RV4958 considered: composed Replay::run_one and device timer have not executed end-to-end against an actual staged ABI-matched provider. Full provider layout/inverse, real output/readback/guards, independent numerical oracle and device timing remain the explicit staged-artifact proof seam. No commit/push, heavy native build, GPU, lease, production or install. Stepwise report: ${WORK_ROOT}/coord-evidence/codex-kab06-native-fixture-bridge/report.md. Device qualification remained open at independent finish.

Lead approved shipping the explicitly opt-in, host-tested KAB06 seam with native qualification pending. The independent host replay, layout-hook, timer and refusal controls support this change. Build the merged source once in the existing gfx1100 build owner, then use the H13 pilot to collect provider/ABI-bound device proof and independent all-element numerical validation. Native parity and performance remain unqualified.

Independent finish integrated all four managed seams and verified 226 host assertions, pinned RKB serialization, table layout hook counts, frozen timer behavior and six behavioral mutations. Lead approved shipping the opt-in host-tested seam with qualification pending. Build the merged source once with the existing gfx1100 owner. The H13 pilot will collect provider/ABI-bound device layout, launch and readback proof, independent all-element numerical admission and guarded timing. Native parity and performance remain unqualified.

## Body

Implement the four KAB04 native-owner seams through an opt-in managed Radiance patch on the existing pin. Admit exact canonical operand bytes, share the selected W4 table/scale planes with the legacy oracle, export the complete checked BF16 output, and freeze timing routes to the checked payload. Preserve existing native replay by default. Host tests must cover roundtrip and refuse malformed sizes, wrong route/table/layout, unchecked output, stale data and unsupported cells. Device qualification belongs to the scheduled H13 window.

## Change Log

- 2026-12-03T11:25:23.095828+00:00 (created-by): Created by agent
- 2026-12-03T11:27:02.473132+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria

## Reviews

- RV4958
- 2026-12-03T19:47:59.790314+00:00 (updated-by): Updated: section:notes
- 2026-12-03T20:03:49.674920+00:00 (updated-by): Updated: section:notes
- 2026-12-03T20:53:14.011684+00:00 (updated-by): Updated: section:notes
- 2026-12-03T20:53:36.118824+00:00 (updated-by): Updated: section:notes
- 2026-12-18T08:40:31.279490+00:00 (state-transition): State: pending → deprecated
