---
id: RUM30
order: 0
plan: patching-radiance-upstream
state: superseded
created-at: '2026-12-05T23:04:21.527134+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P1
work: M
---

# libr3 self-test failures on gfx1100: MXFP4 expert exceptional values and batched h128 decode attention; run the full self-test in a gate

## Description

The full libr3 self-test on gfx1100 fails five checks, identically on the 2.4.1 and 2.5.0 libraries: moe_gemm_mxfp4a8 (two cases with exceptional token values), and attn_decode_h128_gqa16_i8, attn_decode_h128_gqa16_bf16kv, attn_decode_h128_gqa8_bf16kv (verify rows not bit-equal to the same rows decoded one at a time). moe_gemm_iqr is untestable there because its dense comparison row is absent. Earlier work ran only selected cases and no gate runs the full set. Not known yet: whether a served model selects these rows, and whether the fault is upstream code, our rewrites or the check. Evidence: docs/evidence/2026-12-05-radiance-250-gpu-gates.

## Steps

- [x] (2026-12-11, card-free) Establish which served models select the failing rows
- [ ] Delete rows nothing can reach, with their tests (MXFP4 is a retired expert format)
- [ ] For reachable ones: reproduce, size, name the cause, then fix in the provider or report upstream
- [ ] Run the existing self-test of a library when changing or bumping it; add no new release gate

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

r3_selftest on gfx1100 with the shipped library, before and after.

## Effort & Risk



## Standards



## Acceptance Criteria

- Each of the five checks passes, its row is removed, or an upstream report records why the difference is correct.
- No new gating machinery.

## Notes



2026-12-11 reach check on the shipped bundle (2070.6.0, strings of every gfx11 library): the three attention rows (attn_decode_h128_gqa16_i8, attn_decode_h128_gqa16_bf16kv, attn_decode_h128_gqa8_bf16kv) are in no shipped library (libr3d, libr3d-bc, libr3moe, libgeneric_gfx11 carry none; libr3d-bc's own h128 rows are the distinct gqa8w and qrow forms), and their units (r4d_attn_paged_h128_gqa16 and others) are listed in gfx11-not-built.toml, so nothing can select them: that part of the failure is moot and needs no code. moe_gemm_mxfp4a8 is shipped in libr3d.so; the MXFP4 expert format is used by none of the Qwen27B, Qwen4, DeepSeek IQ2 configurations (Flash-Next not checked here); its removal is the RAD47 retirement in RUM34 and the native-loop work in RUM42 step 6, not this item. Remaining here: the self-test of libr3d on gfx1100 when a card window exists, to see whether moe_gemm_mxfp4a8 still fails.

## Change Log

- 2026-12-05T23:04:21.527134+00:00 (created-by): Created by agent
- 2026-12-05T23:04:35.793827+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-05T23:43:21.828415+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria
- 2026-12-12T13:56:21.772387+00:00 (state-transition): State: pending → superseded
