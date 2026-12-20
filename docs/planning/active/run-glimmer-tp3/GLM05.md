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

The R9700 rank runs local GQA 16 on libr4d, which already has the h128 GQA16 rows (#1433 adds their prefill KV split). The XTX ranks run local GQA 8 on gfx1100, where most rows were dropped by RCS29 or later removals. This item makes every XTX attention path select a libr3d-bc row.

| Path on the XTX ranks | Row | Work |
|---|---|---|
| Global decode, verify to 16 | `attn_decode_h128_gqa8_i8` | restore from `rcs29-libr3-restore`; check `q_len` reaches 16 |
| Global verify if decode stops below 16 | `attn_qrow_h128_gqa8_i8_bc` | restore from a39968958 (RUM32 D3-2b slice 1) |
| Window decode and verify | `attn_decode_h128_gqa8w_i8_bc` | extend `q_len <= 8` to `<= 16` |
| Global prefill | `attn_prefill_h128_gqa8_i8` | restore |
| Window prefill | `attn_prefill_h128_gqa8w_i8` | restore |
| Drafter, GQA 4, window | `attn_decode_h128_gqa4_*_bc` | check the drafter's KV format has a row |
| Dense IQ8R GEMMs at K 6,656 | 27B q8 i8 rows | check FFN N 7,424; Q and gate N 1,024; K and V N 128; O and down K 1,024 and 7,424 |

**The one real kernel change** is the window decode row. DFlash2 verifies up to 15 drafts plus the current token, so M reaches 16. Widening the query tile from 8 to 16 doubles the Q tile's LDS and the accumulators' VGPRs. Steps: raise the constraint, size the Q tile and LDS for 16, recheck occupancy, record resources. If timing at M = 1 regresses, keep both instantiations and select by `q_len`.

**GEMM shapes.** K and V at N = 128 is narrow for the i8 GEMM tiles; if no row selects, the fallback is a GEMV-class row at M <= 16 rather than a new GEMM.

## Code Samples & Guidance

Unit-harness cases to add (per row):

```text
attn_decode_h128_gqa8w_i8_bc  q_len {1, 8, 16}  ctx {512, 2048, 8192}  window 2048
attn_decode_h128_gqa8_i8      q_len {1, 8, 16}  ctx {512, 8192, 131072}
attn_prefill_h128_gqa8_i8     M {256, 2048}     ctx {2048, 8192}
attn_prefill_h128_gqa8w_i8    M {256, 2048}     window 2048
identity: gqa8w at window > ctx  ==  gqa8 (bit-identical)
```

Each records VGPRs, spills (must not rise), LDS bytes, replay error against libref and time.

## Files

`engines/radiance/components/libr3d-bc/attn_decode_rows.cpp`, `attn_prefill_rows.cpp`, `attn_tunables.h`, restored kernel sources through the shim, `EXPECTED_ROWS`.

## Validation

Unit harness per row: resources (VGPRs, no new spills, LDS), replay against libref, timing at q_len 1, 8 and 16; the extended window row bit-identical to the restored global row on a case whose window exceeds the context.

## Effort & Risk

Medium; unit harness only, no serving A/B. Risk: the wider window row needs more LDS than gfx1100 allows at the current tile.

## Standards

- libr3d-bc README and the RCS29 restore path: restored rows are class A, listed in `EXPECTED_ROWS`, sources through the shim, not engine-qualified until the gfx1100 harness passes.
- docs/design/radiance-libr3-row-disposition.md: each restored row gets its disposition line updated in the same PR as the restore.
- No new spills against the restored originals; an extended row keeps the narrower instantiation if the wider one is slower at M = 1.
- Unit harness under the GPU lease only; no serving A/B in this item.

## Acceptance Criteria

Every attention path on the XTX ranks selects a libr3d-bc row in a TP3 Glimmer graph, with no libref fallback in the selection report.

## Notes

2026-12-20 planned from analysis only.

## Change Log

- 2026-12-20T05:39:45.216296+00:00 (created-by): Created by claude
- 2026-12-20T05:51:20.502960+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:standards
