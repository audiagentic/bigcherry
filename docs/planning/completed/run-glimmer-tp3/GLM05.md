---
id: GLM05
order: 0
plan: run-glimmer-tp3
state: completed
created-at: '2026-12-20T05:39:45.216296+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P1
work: M
---

# gfx1100 h128 GQA8 attention rows for Glimmer TP3

## Description

The XTX ranks run h128 attention at local GQA 8. Read against the v2.11.0 tag and the bump candidate on 2026-12-21: libr3d-bc registers only the window decode row (q_len <= 8) and the GQA 4 drafter rows. Everything else is either already compiled into libr3d-bc and only unregistered, or needs one new wrapper unit over a libr4d body that libr3d-bc does not yet build. No new kernel is needed if the verify width of 16 is served by libr4d's two-group kernel (kv_rep). Design: [docs/design/glimmer15-tp3-copied-kv-head.md](../../../design/glimmer15-tp3-copied-kv-head.md) section 5.

## Steps

1. Row table (libr3d-bc, class A, each in EXPECTED_ROWS, descriptors copied from libr4d, not rewritten): (a) attn_prefill_h128_gqa8w_i8 and _bf16kv: registration only; the symbols r4d_rad_attn_prefill_h128_gqa8w_{i8,bf16} are in r4d_attn_paged_h128_gqa8w.hip, which libr3d-bc already compiles; (b) attn_qrow_h128_gqa8_i8 and _bf16kv: registration only; defined in r4d_attn_paged_h256_gqa6.hip (DEF_DEC over the gqa-4 rep kernel), already compiled; window >= 0, causal any, q_len <= 16; (c) attn_decode_h128_gqa8_i8 and attn_prefill_h128_gqa8_i8 (+ bf16kv): one new wrapper unit over r4d_attn_paged_gqa8.hip with R4D_ATTN_GQA 8, R4D_ATTN_H128 1, R4D_ATTN_H256 0 (the pattern of r4d_attn_paged_h128_gqa7.hip and the existing gqa8_bs4 wrapper), through the shim headers, no rewrite block; (d) verify width 9 to 16 under attn_paged: the gqa-8 decode rows stop at q_len 8 (64 rows), so a 9 to 16 row verify goes to the prefill row. Preferred fix, no new kernel: register global and window decode rows under attn_paged that launch the qrow body (gqa-4 kernel with kv_rep 2, q_len <= 16, window >= 0) and keep the q_len <= 8 rows for the lower band; fall back to widening the tile only if (d) measures slower than the prefill row. 2. Check the drafter: attn_decode_h128_gqa4 rows for the drafter's cache format (libr3d-bc has bf16 and fp8; libr3d has bf16 and i8; an i8 drafter cache is covered by libr3d only). 3. Check i8 GEMMs at K 6,656 for the XTX shapes (FFN N 7,424; Q and gate N 1,024; K and V N 128; O and down K 1,024 and 7,424). 4. Row-disposition doc: update each restored row's line in the same PR. 5. Proof for each row (see Validation).

## Detailed Solution & Technical Design

**What exists.** libr3d-bc: attn_decode_h128_gqa8w_i8_bc (q_len <= 8, window >= 1), attn_decode_h128_gqa4_{bf16kv,fp8kv}_bc (q_len <= 16). libr3d (upstream, gfx11): attn_decode_h128_gqa8w_i8 (1 to 8 positions) and attn_decode_h128_gqa4_{bf16kv,i8}. Upstream libhalo carries the rest (decode gqa8, prefill gqa8 and gqa8w, qrow gqa8) but libhalo is not built for gfx1100, so those are source, not rows.

| path on the XTX ranks | row | state | work |
|---|---|---|---|
| window decode, 1 to 8 | attn_decode_h128_gqa8w_i8_bc | present | none |
| window prefill | attn_prefill_h128_gqa8w_i8 | unit compiled, row unregistered | register (S) |
| global prefill | attn_prefill_h128_gqa8_i8 | not built | wrapper unit + register (S to M) |
| global decode 1 to 8 | attn_decode_h128_gqa8_i8 | not built | same wrapper (S) |
| verify 9 to 16, global and window | qrow body under attn_paged | not registered | register under attn_paged, constraint q_len <= 16, window >= 0 (M, needs timing) |
| drafter GQA 4, q_len <= 16 | attn_decode_h128_gqa4_* | present | cache-format check (S) |

Why no tile widening: libr4d's own answer for gqa 8 at q_len 16 is the qrow row, which maps each KV head onto two query groups of 4 and so reuses the gqa-4 tile (q_len * 4 <= 64). The target model's block asks op attn_paged only (museglimmer.cpp: RAD_RANGE q_len 1..max_tok), never attn_paged_qrow, which only the gemma4 and dflash1 blocks ask for. So the qrow body must be offered under attn_paged to reach it.

**Gating risk.** Without (c) every Glimmer prefill and global decode on the XTX falls to libref (the unit is not compiled today); a startup that must not fall back fails closed (spec section 17), so (c) blocks any first run. The window layers alone (39 of 52) need (a) and the existing decode row.

**Compile risk.** gfx1100 attention rows spill heavily already (the h256 prefill rows run at 240 VGPRs with 36 to 317 spilled in both 2.9.0 and 2.11.0): the h128 GQA 8 prefill must be recorded against the old libr3 build before it is accepted.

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

engines/radiance/components/libr3d-bc/attn_decode_rows.cpp, attn_prefill_rows.cpp, a new attn_h128_gqa8_rows.cpp, units/ wrapper for r4d_attn_paged_gqa8 (H128 only), CMakeLists.txt, attn_tunables.h, tools/tests/release/test_attn_h128_gqa8_in_libr3d_bc.py and its fixture, tools/tests/release/test_libr3d_bc_reference_rows.py (EXPECTED_ROWS), docs/design/radiance-libr3-row-disposition.md, docs/evidence/<date>-glm05-h128-gqa8-rows.

## Validation

Each row, three kinds of proof, in the order of the RCS29 S08d/S08e precedent (docs/evidence/2026-12-08-rcs29-attn-gqa12): 1. Row table: a fixture of libr4d's descriptors after macro expansion (tools/tests/release/fixtures/libr4d_attn_h128_gqa8_rows.json, a new test_attn_h128_gqa8_in_libr3d_bc.py in the style of test_attn_gqa8_bs4_in_libr3d_bc.py, refreshed with --refresh against the pinned source), field for field including constraints, priority, chain and concurrent answers, with mutation checks; EXPECTED_ROWS in test_libr3d_bc_reference_rows and test_attn_prefill_built_so raised by the new row count; a built-unchanged check (no rewrite block, one wrapper). 2. Resource records: VGPRs, spilled VGPRs, scratch and LDS for every instantiation from the built libr3d-bc.so (co.py and llvm-readelf notes), against the old libr3 build of the same unit at the rcs29-libr3-restore tag; no row may spill more than the original; plus tools/lab/radiance/unit_asm_compare.py for the unchanged-unit assembly compare. 3. Outputs on a card (one gfx1100, gpu0 lease, card window from the lead): tools/tests/release/own_rows_output_compare.py records case, input hash and output hash for each new row and runs rad-kbench against libref; cases: q_len {1, 8, 9, 16} x ctx {512, 2048, 8192} x window {0, 2048} for decode and verify, prefill M {256, 2048} with and without window; identity: gqa8w at window > ctx equals the gqa8 row; qrow body equals the gqa-8 decode row on q_len <= 8 within rad-kbench's tolerance (not bit-identical: a different reduction grouping). Timing at q_len 1, 8, 9 and 16 decides (d): qrow body against the prefill row at 9 to 16.

## Effort & Risk

Medium; unit harness only, no serving A/B. Risk: the wider window row needs more LDS than gfx1100 allows at the current tile.

## Standards

- libr3d-bc README and the RCS29 restore path: restored rows are class A, listed in `EXPECTED_ROWS`, sources through the shim, not engine-qualified until the gfx1100 harness passes.
- docs/design/radiance-libr3-row-disposition.md: each restored row gets its disposition line updated in the same PR as the restore.
- No new spills against the restored originals; an extended row keeps the narrower instantiation if the wider one is slower at M = 1.
- Unit harness under the GPU lease only; no serving A/B in this item.

## Acceptance Criteria

Every attention path on the XTX ranks selects a device row in a TP3 Glimmer graph, with no libref fallback in the selection report: the model's own paths from libr3d-bc, the drafter's decode from upstream's libr3d row (preferred over a BigCherry row: less of our own code).

## Notes

2026-12-20 planned from analysis only.

2026-12-20 planned from analysis only. 2026-12-21 revised from a read of the v2.11.0 tag and node/bump-port-ts3: three of the five rows need registration only, one needs a wrapper unit, and the 16-wide verify can reuse the qrow body instead of a wider tile. Not run: nothing here was built or measured. Dependencies outside this item: GLM03 (kvfirst) and GLM04 (museglimmer opt-in) are needed before a TP3 start; the rows alone allow a TP2 control on the XTX pair to select libr3d-bc rows for prefill. 2.11.0 plugin facts are in tmp notes NCK01 and GLM05 under newmodels (scratch).

2026-12-22 (AEDT) checked against the kept GLM06 TP3 engine logs (selection section, rank 0, gfx1100); left open.
Device selections for attn_paged: attn_decode_h128_gqa8_i8_bc, attn_decode_h128_gqa8w_i8_bc, attn_prefill_h128_gqa8_i8_bc, attn_prefill_h128_gqa8w_i8_bc, attn_qrow_h128_gqa8_i8_bc (libr3d-bc), and attn_decode_h128_gqa4_i8 (libr3d, the drafter's i8 cache, as step 2 expected). No device libref: the only libref entries are host-domain ("libref (host)" in the kernel selection line; Qwen 27B and Flash-Next logs list the same ref_attn_paged host entry).
Not met as written: "every attention path selects a libr3d-bc row" - the drafter's decode selects a libr3d row. Also outstanding from Validation and needing a card: output hashes (own_rows_output_compare.py) and q_len 16 timing. The i8 replay is carried by GLM02/GLM07 end to end, agreed with the lead (docs/evidence/2026-12-21-glm05-h128-gqa8-rows).

2026-12-22 (AEDT) the unit this item added (attn_h128_gqa8) now opts into the exact native int8 prefill form (GLM11): same bytes, about half the time on long contexts. Evidence: docs/evidence/2026-12-22-glm11-exact-gqa8.

2026-12-22 (AEDT) lead: the drafter's gqa4 i8 decode row coming from upstream's libr3d is fine, not a defect. Left open for the card run: output hashes and q_len 16 timing, by <dev-root>/tmp/bigcherry/glm05/card-check/glm05_card_check.py --repo <checkout> (bf16 KV; libref cannot describe the i8 cache).

2026-12-22 (AEDT) completed, lead's call. Acceptance reworded so the drafter's decode may use upstream's libr3d row. Card check on one gfx1100 (release 2110.12.0, bf16 KV): the h128 gqa8 libr3d-bc decode, prefill, prefill-w and qrow rows launch and pass against libref (1030 cases checked over all rows, 0 diverged, 538 hashes); the 119 failures are libr3d's generic paged rows refusing shapes. The i8 rows are not hashed (libref cannot describe the i8 cache); their correctness is carried end to end by GLM02 and GLM07.

## Change Log

- 2026-12-20T05:39:45.216296+00:00 (created-by): Created by claude
- 2026-12-20T05:51:20.502960+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:standards
- 2026-12-20T22:08:27.457877+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:notes
- 2026-12-22T00:06:55.548834+00:00 (updated-by): Updated: section:notes
- 2026-12-22T00:36:04.620350+00:00 (updated-by): Updated: section:notes
- 2026-12-22T02:18:36.934612+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-22T02:18:42.726545+00:00 (updated-by): Updated: section:notes
- 2026-12-22T02:18:48.530526+00:00 (state-transition): State: pending → completed
