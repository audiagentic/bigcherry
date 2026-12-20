---
id: GLM05
order: 0
plan: run-glimmer-tp3
state: pending
created-at: '2026-12-20T05:39:45.216296+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P1
work: M
---

# gfx1100 h128 GQA8 attention rows for Glimmer TP3

## Description

The XTX ranks run h128 attention at local GQA 8. Most rows exist in history; the windowed decode row needs extending from 8 to 16 query tokens. Design: [docs/design/glimmer15-tp3-copied-kv-head.md](../../../design/glimmer15-tp3-copied-kv-head.md) section 5.

## Steps

1. Restore from `rcs29-libr3-restore`: `attn_decode_h128_gqa8_i8`, `attn_prefill_h128_gqa8_i8`, `attn_prefill_h128_gqa8w_i8`; from restore point a39968958 (RUM32 D3-2b slice 1), `attn_qrow_h128_gqa8_i8_bc` if the decode row's `q_len` limit is below 16. Class A into libr3d-bc, each in `EXPECTED_ROWS`.
2. Extend `attn_decode_h128_gqa8w_i8_bc` from `q_len <= 8` to `q_len <= 16`: query tile and LDS sizing, constraint, resource record. Keep a `q_len <= 8` instantiation if the wider one is slower at small M.
3. Check the drafter's KV format has an `attn_decode_h128_gqa4_*_bc` row at window and `q_len <= 16`.
4. Check i8 GEMMs select at K = 6,656 for the XTX shapes (FFN N 7,424; Q and gate N 1,024; K and V N 128; O and down K 1,024 and 7,424).

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

`engines/radiance/components/libr3d-bc/attn_decode_rows.cpp`, `attn_prefill_rows.cpp`, `attn_tunables.h`, restored kernel sources through the shim, `EXPECTED_ROWS`.

## Validation

Unit harness per row: resources (VGPRs, no new spills, LDS), replay against libref, timing at q_len 1, 8 and 16; the extended window row bit-identical to the restored global row on a case whose window exceeds the context.

## Effort & Risk

Medium; unit harness only, no serving A/B. Risk: the wider window row needs more LDS than gfx1100 allows at the current tile.

## Standards



## Acceptance Criteria

Every attention path on the XTX ranks selects a libr3d-bc row in a TP3 Glimmer graph, with no libref fallback in the selection report.

## Notes

2026-12-20 planned from analysis only.

## Change Log

- 2026-12-20T05:39:45.216296+00:00 (created-by): Created by claude
