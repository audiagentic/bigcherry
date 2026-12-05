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

2026-12-05: the slower cells are real. Causes: on gfx1030 the provider row's zero write for dropped rows; on gfx1201 and gfx1030 the down projection only, traced on gfx1201 to the provider kernel's signature (four class structs by value, run-time class choice). A flat two-class signature plus a helper-only skip of the fill leaves gfx1201 within +0.46% (dense row 4 +0.25 to +0.32%, dropped rows 1/2/4 +0.20 to +0.46%), so the no-slower gate is still not met. Decision with the lead: keep the private down path, reroute and delete nothing. Sweep-only W4 rows forms could be deleted with the owner's approval. Evidence: docs/evidence/RUM19-w4-small-row-migration/signature-and-dropped-fill.md.

2026-12-06: bounded child of RUM26. Scope: register the retained output-lane and quad-16 kernels as a helper-only plugin row (device code unchanged), then the measured crossover tunable, then the small-row forms. Accept on bit-identical replay hashes on gfx1030, gfx1100 and gfx1201, no loss against the handcrafted control, no engine-visible row without full op semantics, no private W4 launch dispatch left. Do not substitute the slower provider row.

2026-12-06: `r3_moe_worker --replay[-sweep]` refuses a multi-helper manifest (`GPU lane preparation failed`); how it was replayed instead: docs/evidence/2026-12-06-rum26-w4-anchor/README.md.

## Change Log

- 2026-12-04T23:11:09.561001+00:00 (created-by): Created by bigcherry-2
- renumbered from RUM24, whose id another branch had taken
- 2026-12-05T08:15:27.083956+00:00 (updated-by): Updated: section:notes
- 2026-12-05T23:03:45.084585+00:00 (updated-by): Updated: section:notes
