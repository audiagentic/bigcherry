---
id: RUM25
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-05T00:02:01.219194+00:00'
breadth: ''
skill: ''
created-by: bigcherry-2
work: M
priority: P1
---

# RUM19 option B: shared native W4NL64 rows on Runner device-selected layer tables; delete the Runner's private W4 launch paths

## Description

The pre-queued small lane needs device-side routing and per-layer table selection, so the Runner's front stays and the projections launch the provider row. Spike on gfx1030 (two-layer fixture): launch_on(moe_gemm_w4a8, table_tensor(w.gu_code/dn_code)) accepts device-selected pointer tables, is bit-exact on both layers at rows 1,2,4,8,32,512, and runs bc_moe_w4nl_rows_kernel at row 1. Managed RAD_ISSUE operands cannot carry such a table (a raw operand has rank <= 2; the provider needs rank 3), so the launch stays on the provider row ABI the Runner already uses. Remaining: A/A-judged timing on gfx1100 and gfx1201; route W4 decode (today lane_moe_gemv_w4h2) to the provider row; delete the private W4 GEMV dispatch once no arch regresses (kernel removal needs the owner's approval; sweep-only forms RowLane8/16, Quad8, StockReplay are not removed without it); quantiser and gather launches are separate.

## Steps



## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation



## Effort & Risk



## Standards



## Acceptance Criteria



## Notes

## Change Log

- 2026-12-04T23:11:09.561001+00:00 (created-by): Created by bigcherry-2
- renumbered from RUM24, whose id another branch had taken
