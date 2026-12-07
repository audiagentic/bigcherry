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

Owner 2026-12-02 helper-first: broad libr3d/libhalo adoption, private-symbol removal and provider shrink remain later P2; retain RCS15-18 historical nonadoption, RCS23 overlays, KAB01/RCS27 tools. Only actual missing or incompatible native rows blocking RUM19/RUM17 static W4/IQ8R/IQ2 may be addressed early, with affected oracle/performance. Existing qualified libr3/libr2/libbciqr/libbcgfx12 rows can serve shared native runtime if eligible. No blanket native provider substitution or rebuild of all families as helper gate.

Native plugin audit: libbciqr is registered via rad_add_plugin, has origin/exclusion ownership, but dlsym private layout/launch and mangled split-counter/narrow helpers couples it to libr3/libr4d. Both overlays return concurrent=0, several IQR rows lack opd_shape; quantify lost overlap and fixture gaps, never flip concurrency without state isolation proof. libbcgfx12 installed but absent from checked shipped YAML hierarchies; no assumed pickup. Audit actual effective settings/graph and delegation, avoid broad first-library match or private fallback that masks winner. Native callbacks/shared provider source or minimal managed patch if private shared state essential. Broad cleanup later; only affected W4/IQ8R blockers now. Preserve owned faster rows, origin integration and archive/rollback.

RSC35 additional provider consumer: native libhalo gfx1100 i8a8h group128 expert row is an eligible-by-constraints candidate, not proof of actual layout/issue or speed. H256 GQA8 native libhalo rows at reviewed pin require page16, not Qwen4 page4; libr3d IQR specialized 512/top10/K2560 rows do not cover Qwen4. Keep libr3/libr4d as matched baseline; evaluate native halo family only on exact Qwen4 GU/down and shared existing-model cells. For missing GQA8 page4 use narrow public rad_add_plugin/RadKernelInfo overlay with matched source body, exact constraints, opd_shape/layout/relayout/fusion/scratch/concurrency and unique symbols; no private dlsym, duplicate registry or broad provider ordering. If public ABI cannot carry required hooks, retain smallest managed generic seam. Coordinate RCS27 catalogue failure and existing RUM20 ordering; no blanket substitution or new A prerequisite. Record actual issued winners and retired source bytes, preserve current optimized rows and rollback. RSC35 owns model-specific bridge lifecycle.

Owner 2026-12-07: libr3 retires into libr3d-bc (native libs unpatched, our rows ahead, upstream source included not copied). Card-free survey of the 17 libr3 native blocks, rewrites.txt and the shelved set: [docs/evidence/2026-12-07-libr3-retirement-survey](../../../evidence/2026-12-07-libr3-retirement-survey/README.md). No block is a proven (a) (needs replay hashes on a card); `r4d_moe` w4nl64a8h has no libr3d row; DS41 prefetch and the six shelved files are production-unreached (c), but the MXFP4 trio and the RAD47 rule are reached (the q6 and q4bc 27B containers carry an MXFP4 DFlash drafter: [reach table](../../../evidence/2026-12-07-rcs29-config-reach/README.md)) and stay; four blocks rewrite patch-provided headers and need an include seam before any move. Next: per-config debug-graph reach table, then delete the confirmed (c) set. The 2026-11-30 rule stands: nothing moves without identical output or a measured gain.

2026-12-07 owner direction (supersedes the 2026-11-30 low-priority note): libr3 is retired into libr3d-bc and the engine runs on Radiance-approved extension points (native libr3d rows unpatched, our own rows in libr3d-bc listed ahead, upstream source included never copied); retired implementations are deleted in the same change as their last caller and the patch and custom surface shrinks with them. Programme, each step proved by the unit harness or one short per-card lease (no per-change serving A/B), each a PR: P0 card-free: include seam option A for the four patch-provided headers (rad0017/rad0051/rad0053 fold the gfx11 text under an arch guard, delete the four native .rw, gfx1201 object compared before and after); DS41 exclusion compile-proved; per-config reach table (done, #2365); guard test_kernel_list_order (done). P1 one gpu0 lease: settle the (a) candidates (logits_gemm_i8, M=1 cells of i8a8) by replay hashes against the native libr3d rows; delete each libr3 block where hashes are identical. P2 row moves into libr3d-bc in hot-path order (8a8 prefill tile plus dt16, w4nl64a8h MoE, narrow i8a8, attention bodies, all-reduce blocks, hc/quant/norm/GDN units libr3 still compiles) from the GPT row-by-row design: each row built by including the pristine upstream unit, constraints from the row tables, no hand-picked constants, harness replay hash plus one short lease. P3 retirement: when no reachable band is served only by libr3, drop libr3 from every config kernels: list and the release bundle, delete components/libr3, rewrites.txt, native/*.rw, r3_compat.h and the patch shims that existed only for it, update test_kernel_list_order and the model-constant guard in the same PR, then Gate E. Constraints: a row moves or goes only where the harness proves identical output or a measurement shows a gain (RCS29 rule), engine-level behaviour decides (libr3d slice 1 was dropped for hash change and -7.5 percent Flash-Next decode); libr3d must never be listed ahead of libr3_generic; every refusal is loud, no fallback shim. Owners: lead drives, bigcherry-2 implements card-free slices, GPT designs one row family at a time (<40 min), 27B for mechanical edits.

## Change Log

- 2026-11-30T04:22:54.499538+00:00 (created-by): Created by agent
- 2026-11-30T05:41:19.243556+00:00 (updated-by): Updated: section:notes
- 2026-11-30T05:42:39.910511+00:00 (updated-by): Updated: section:notes
- 2026-11-30T05:44:48.645589+00:00 (updated-by): Updated: priority='P2'
- 2026-11-30T07:23:17.187077+00:00 (updated-by): Updated: section:notes
- 2026-12-02T06:01:22.091441+00:00 (updated-by): Updated: section:notes
- 2026-12-02T21:38:58.751573+00:00 (updated-by): Updated: section:notes
- 2026-12-04T12:15:36.557710+00:00 (updated-by): Updated: section:notes
- 2026-12-07T00:00:00+00:00 (updated-by): Updated: section:notes
- 2026-12-07T07:59:06.247111+00:00 (updated-by): Updated: section:notes
