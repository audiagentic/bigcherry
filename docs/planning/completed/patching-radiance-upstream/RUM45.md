---
id: RUM45
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-08T09:10:56.654806+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-2
work: M
priority: P3
---

# Move libr3d-bc's int8 logits head to libr4d's logits_gemm_i8 row (accepted rounding difference until then)

## Description

`logits_gemm_i8_bc` is upstream libr3d's int8 head, not libr4d's. Against libr3's `logits_gemm_i8` on the same inputs it differs at float rounding (relative L2 at most 9.8e-8, largest element 2.1e-7 of the peak, 8 cases on the 27B IQ8R and Flash-Next containers); both rows are 1.6e-3 to 1.8e-3 from libref. The team lead accepted the difference on 2026-12-08. Not a blocker for the libr3 removal (RCS29 S14).

## Steps

- [x] 1. (2026-12-13, built for gfx1100; card-free tests pass) Move libr4d's `r4d_logits_gemm_i8.hip` row (gfx12 WMMA through the shim, its layout hooks, chain 2) into libr3d-bc and delete the libr3d unit.
- [x] 2. (2026-12-13, card window: only the eight logits_gemm_i8_bc cases changed, rel L2 1.3e-8 to 9.8e-8) Own-row output compare (one gfx1100 card; the single scripted window): expect bit-equal, and drop the row's entry from the expected table.
- [x] 3. (dropped 2026-12-13: no per-change serving A/B; the D3-2 kbench shows stock libr3d logits_gemm equal to the row, 0.94 to 0.98 of its time, so the row itself is a deletion candidate in the next D3 slice) Served ABBA on a configuration that selects it (any 27B q8, Flash-Next or Qwen4).

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

`tools/tests/release/own_rows_output_compare.py` (needs one gfx1100 card).

## Effort & Risk



## Standards



## Acceptance Criteria

Bit-equal to libr3's row (built from the restore tag once libr3 is removed), served text unchanged, decode ms/step not worse.

## Notes

2026-12-13: step 1 is in place: `logits_gemm_i8_bc` is libr4d's `r4d_logits_gemm_i8.hip` through the shim headers with libr4d's constraints, launcher and layout/relayout/unrelayout hooks, and answers chain 2 as libr4d's row does (the libr3d row answered 0); `logits_i8.hip` and the libr3d unit are gone from the component. The recorded outputs in `fixtures/libr3d_bc_own_rows_outputs.json` still hold the old row's bytes: `own_rows_output_compare.py --record` on one gfx1100 card refreshes them and shows the difference against the old record (expected: rounding at 1e-7 relative).



## Change Log

- 2026-12-08T09:10:56.654806+00:00 (created-by): Created by bigcherry-2
- 2026-12-08T09:11:47.917798+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria

2026-12-13: card window (own-row compare, one gfx1100 card, 27B IQ8R and Flash-Next containers): only the eight logits_gemm_i8_bc cases changed bytes, every other own row is byte-identical, and the fixture is re-recorded. New row against the pre-change libr3d-bc row on the same inputs: relative L2 1.3e-8 to 9.8e-8, largest element 2.1e-7 of the peak, the accepted rounding of 2026-12-08. Against libref both containers pass (worst rel_l2 1.805e-3 and 1.707e-3).
- 2026-12-13T04:13:47.332688+00:00 (state-transition): State: pending → completed
