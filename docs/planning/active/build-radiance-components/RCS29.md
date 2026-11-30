---
id: RCS29
order: 0
plan: build-radiance-components
state: pending
created-at: '2026-11-30T04:22:54.499538+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P1
work: L
---

# Adopt native RDNA3 providers by family and shrink owned IQR extensions

## Description

REL02 follow-on after working 2.4.x baseline; RCS15 and RCS23 delivered earlier inventory/overlay, not a new migration framework. Native libhalo now targets gfx1100 and libr3d covers RDNA3. Retain mixed-rank and local performance delta.

## Steps

1. Reuse RCS26/27 and RCS15 matrix; join actual config/graph/issue, row bands, dtype, layout, chain and arch. 2. Test native sampling, gather, norm, quant, GDN and GEMM family by family; retain unsupported rows. 3. Resolve bc-iqr provider coupling; it currently dlopens libr3/libr4d and private symbols, not halo/r3d. Prefer public callbacks; no blind alias across layouts. 4. Migrate one proven family at a time, archive removed rewrites and measure footprint. Keep baseline rollback.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

components/{libr3,bc-iqr}/; upstream libhalo/libr3d; origins.toml; RCS26/27 unit_harness and native tools.

## Validation

Same-target A/B/libref, matched byte/layout and quality, actual per-rank selection and chain/collective semantics; U6/U7, group256, fused prefill, weighted vocab, packed KV, mixed TP3 and helper canaries as affected.

## Effort & Risk



## Standards



## Acceptance Criteria

Native rows adopted only with independent correctness and no regression; actual provider confirmed; retire proven owned code, not just rename; no unsupported fallback. No full provider migration required for REL02 baseline.

## Notes

## Change Log

- 2026-11-30T04:22:54.499538+00:00 (created-by): Created by agent
