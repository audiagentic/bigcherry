---
id: RUM30
order: 0
plan: patching-radiance-upstream
state: pending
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

- [ ] Establish which served models select the failing rows
- [ ] For each failure: reproduce, size the difference, name the cause (upstream, rewrite or check)
- [ ] Fix, or report upstream with a reproduction; MXFP4 is a retired expert format, so delete that row if nothing can reach it
- [ ] Run the full self-test of each shipped library as part of a library change or bump

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

r3_selftest on gfx1100 with the shipped library, before and after.

## Effort & Risk



## Standards



## Acceptance Criteria

- Each of the five checks passes, or its row is removed, or an upstream report records why the difference is correct behaviour.
- A bump or library change runs the full self-tests.

## Notes



## Change Log

- 2026-12-05T23:04:21.527134+00:00 (created-by): Created by agent
- 2026-12-05T23:04:35.793827+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
