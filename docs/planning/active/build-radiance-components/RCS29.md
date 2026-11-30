---
id: RCS29
order: 0
plan: build-radiance-components
state: pending
created-at: '2026-11-30T04:22:54.499538+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P2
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

Owner direction 2026-11-30: do not replace working owned kernels just to remove duplication. Lower priority than RUM16 engine patch contraction; revisit only measured maintenance or performance benefit (not a requirement to migrate every family). libr3 native rewrite coupling remains distinct; independent ABI/compile qualification retained. See RUM16 source review.

RCS30 disposition: retain bc-gfx12 in 2.4.1 baseline; own any later native provider replacement/retirement here, based on actual winning rows and measured equivalence, not YAML grep. No new plan or independent pre-bump GPU requirement.

## Change Log

- 2026-11-30T04:22:54.499538+00:00 (created-by): Created by agent
- 2026-11-30T05:41:19.243556+00:00 (updated-by): Updated: section:notes
- 2026-11-30T05:42:39.910511+00:00 (updated-by): Updated: section:notes
- 2026-11-30T05:44:48.645589+00:00 (updated-by): Updated: priority='P2'
- 2026-11-30T07:23:17.187077+00:00 (updated-by): Updated: section:notes
