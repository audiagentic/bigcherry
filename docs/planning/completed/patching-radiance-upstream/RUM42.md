---
id: RUM42
order: 0
plan: patching-radiance-upstream
state: superseded
created-at: '2026-12-07T13:05:38.872511+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-2
work: M
priority: P2
---

# Upstream seams that let libr3d-bc drop its last rewrite residue: activation allocation extent (MoE) and settings-driven instantiation (attention)

## Description

RCS29 moves libr3's kernels into libr3d-bc as libr4d's own units plus as little rewriting as possible. Two residues remain that only an upstream (or engine) seam can remove: (1) the MoE grouped GEMM's activation tile allocation extent in shared memory (libr3 block 7, kept in libr3d-bc as native/r4d_moe.hip.rw, measured +1.8 to 2.5 percent on Flash-Next gate_up), (2) the attention prefill instantiation chosen by the attn_native manifest setting, read by an owned launcher through the process-wide accessor bc_engine_settings_snapshot() (RCS29 S08a). This item proposes the seams and retires the residues.

## Steps

- [ ] 1. Allocation extent: propose to upstream a plugin-overridable activation allocation extent for the grouped MoE GEMM (default: the current extent, addressing unchanged: stage8_store and frag keep lds_pitch). libr3d-bc then supplies the half-staging extent (bcg_moe_act_extent_row) and native/r4d_moe.hip.rw is deleted. Evidence: docs/evidence/2026-12-07-rcs29-moe-w4i8-ab and 2026-12-08-rcs29-moe-w4i8-rows. Note: it is an allocation extent (later shared arrays, register allocation, occupancy), not a pitch, and no bank-conflict claim is made.
- [ ] 2. Attention instantiation and its setting (RCS29 S08a, PR #2389). Two parts, both needed: (a) EXIT OF THE LAUNCH-SITE REWRITE: a plugin-chosen instantiation-option hook upstream, so the plugin supplies the option bits of the prefill (and decode) launch instead of libr3d-bc rewriting the six launch-site blocks of native/r4d_attn_paged_h256_gqa6.hip.rw (the choice lives inside the static prefill_launch template, which also owns geometry, splits, CHK() and prefill_combine(); a launcher in the plugin would duplicate all of it); (b) EXIT OF THE ACCESSOR: a registration-time setting, i.e. the engine's attn_native manifest value delivered to the plugin when it registers (the managed engine installs settings before plugin load) or as a RadArgs field, replacing bc_engine_settings_snapshot() in the launch sites. Value audit of the residue: kept because the choice lives inside a static template that owns geometry, splits and combine, not for a measured gain; drop it at the engine level if attn_native=0 and attn_native=1 are equal on the served graph. Then libr3d-bc no longer includes bc_engine_settings.h and the block file is deleted.
- [ ] 3. r4d_cfg.cpp (RCS29 S07c, renamed from moe_cfg.cpp in S08a) duplicates libr4d's untuned defaults: r4d_cfg_gemm (wv 1, sk 0, mb 0, npw 1, nt 1) because libr4d defines it only inside the whole row table, and r4d_cfg_split (default 0, supplied splits win, pinned against tAttnSplit). Ask upstream to move all of them to a header or a small unit the plugin can build, then delete r4d_cfg.cpp and its pin tests. RCS29 S09 added three more local restatements: r4d_cfg_prefetch_nb (the tPrefetch default 64), r4d_gdn_dims (128 / 128 / 64, defined in the chunk-scan unit) and, in dense_gdn_rows.cpp, the geometry-legality callback r4d_tune_valid_gemm plus the three tunable tables (tGemmSkinny, tGemmBf16Tiled, tPrefetch), all pinned against the built libr3 by test_dense_gdn_built_hooks.py. Upstream exit: a reusable tuning-policy header in libr4d (tunable tables, tune_valid callbacks, the cfg hooks) that rows tables of any plugin can include, replacing these copies.
- [ ] 4. r3_-named helpers (RCS29 S08a): rad0051's owned headers (bc_b16_prefill_impl.h, bc_b16_decode_impl.h) call r3_-named helpers; libr3d-bc supplies them in shim/bc_gfx11_attn.h over the bcg_ primitives. Migrate rad0051's consumers off the r3_ names to engine-neutral names, consolidate the duplicated fragment bodies (r3_ld16_f16 and r3_pair8_f16_native have real bodies in the shim and in libr3's r3_compat.h), and delete the r3_ forwarding names after libr3 retires; no permanent alias. Two copies of the E4M3-to-f16 header (bcg_e4m3_f16.h and libr3's r3_e4m3_f16.h, byte-equal by test) also collapse to one at S14.
- [ ] 5. The grouped MoE unit's native E4M3 W4 form (RCS29 S13 helper rows): libr3d-bc carries libr3's whole `native/r4d_moe.hip.rw` (ten blocks), `r3_moe_settings.h` and the helper functions it calls (`shim/bc_moe_native.h`: E4M3 to bf16 / f16 widening, the half-staged tile read and write, the bf16 WMMA wrapper). It serves the gfx1100 MoE helper's `moe_gemm_w4a8`. Exit: the form upstream in `r4d_moe.hip` behind a plugin-supplied form choice (the same seam as step 2a), or a served measurement showing the original gfx12-layout form is as fast on the helper, after which the blocks and the header go.
- [x] 6. (DONE 2026-12-13: the owner retired the 27B q4bc/q6/q6bc configurations; their five configs, the three MXFP4 rows, the two quantiser rows only they selected, the three .rw files (29 blocks), shim/bc_mxfp4_native.h and the MXFP4 launch configuration are removed; restore point: tag archive/rum42-27b-mxfp4-configs-20261213.) The MXFP4 GEMM units' native loops (RCS29 S13 audit rows): libr3d-bc carries libr3's `native/r4d_gemm_mxfp4a8_{decode,gemv,tiled}.hip.rw` and the helper text they call (`shim/bc_mxfp4_native.h`: MXFP4 to bf16 lookup tables, row exchange and staged-row reads), and the gfx11 decode-row bound of RAD47. Used by the 27B TP3 q4bc and q6 configurations. Exit: the forms upstream in the units behind a gfx11 hook, or those configurations retired.
- [x] 7. Fold libbciqr into libr4d-bc (2026-12-13, owner question): both are BigCherry overlays on the same upstream libr4d base and load in the same --kernels position; libbciqr (gfx1100 and gfx1201, five IQR rows over libr4d units, origins.toml, bc_8a8_host.cpp) predates libr4d-bc (gfx1201, one row, registry shared with libr2d-bc). One overlay per upstream library is the target: move the bc-iqr units and origins.toml into libr4d-bc, widen its targets to gfx1100 and gfx1201, replace libbciqr in every config kernels list (about 20) and in the release bundle, delete the bc-iqr component. Proof is the unit harness overlay-build and overlay-measure on both architectures (output hashes and resource records unchanged); no serving run. Done on gfx1201 (2026-12-14, see the step 7 evidence): hashes clean, resource records unchanged, disassembly identical; the harness timing rule flagged two families on noise only. The gfx1100 overlay-measure was not run. libr3moe stays separate: it is the remote-MoE hand-off plugin, not a row overlay.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Per step: the libr3d-bc unit builds without the rewrite block or accessor; per-kernel asm of every instantiation equals the previous owned form (descriptors included); the S07b served ABBA (Flash-Next tp2 int8 route, same prompts) is the Gate E check that nothing regressed.

## Effort & Risk

Medium. Upstream may not want an extent override; fallback is to keep the one-block residue, whose guard test equates it with libr3's until S14 and then pins its own semantics.

## Standards



## Acceptance Criteria

native/r4d_moe.hip.rw, native/r4d_attn_paged_h256_gqa6.hip.rw, the attention accessor call (bc_engine_settings.h), r4d_cfg.cpp and the r3_-named helper layer (shim/bc_gfx11_attn.h forwarding names) are gone from libr3d-bc, each replaced by the upstream or engine seam, with asm identical to before.

## Notes

2026-12-11: RUM16 is the programme and RUM32 D3 owns native row substitution; this item owns remaining upstream/owned-unit rewrite exits, not a second migration. Current libr3d-bc inventory (2026-12-15 count): four native/*.rw files (93, 70, 156 and 240 lines) plus rewrites.txt (4 lines), five files and 563 lines. Reconcile each consumer with D3; if a native row qualifies and removes the last consumer, delete its rewrite rather than request an unnecessary upstream hook. S14 libr3 removal is complete (#2490/#2500); no live old comparator. Use current fixtures/native reference and same-pin measured parity. Track the five files until zero, including the instruction rule.

RUM37 exit (2026-12-08): rad0002 now skips the remote-MoE ticket setter for an encoder pass by reading b->enc in its own ctx.cpp/engine.cpp edits (the bridge infers 'outside a scheduler parent' from the batch). Permanent form: the engine declares the execution scope of every pass to the extension (scheduler parent / encoder pass outside a parent / child pass of a parent), the engine classifies, the helper plugin owns the policy; a core-side 'encoder pass needs no admission' marker, so the bridge needs no inference from b->enc. Also the permanent exit for the libr3 row-subset idea: an upstream row-subset mechanism.



RCS29 S10 exit: libr3d-bc builds r4d_fused_quant.hip and the all-reduce units behind the host-mailbox collective rows (r4d_ar_entry, r4d_ar_gather_2rank, r4d_ar_oneshot_2rank_exact, r4d_ar_oneshot_2rank_wht6, r4d_ar_ln_had_quant_i8) with one textual rule in rewrites.txt (it replaced the fused-quant block when the collectives moved), the all-reduce quantiser kernels' gfx12-only `s_wait_storecnt` turned into gfx11's `s_waitcnt_vscnt` (the same counter; libr3's rewrites.txt carries the same rule). Ask upstream to guard that wait by architecture (or to spell it with a builtin both targets accept) so the unit builds unchanged on gfx11, then delete the rule and its pin tests.

Exit candidate (from the #2410 review): the stored-plan key now carries every option the native YAML states as the YAML reader's own source text (lexical: 0.5 vs 0.50 or 1k vs 1024 re-measure once, accepted as conservative). The permanent fix is an upstream typed canonical option value (the engine reports each stated option parsed and canonicalised); then the key needs no lexical caveat.

2026-12-13 inventory (card-free; per file the purpose, the configs that issue it, the exit). The eight files of that inventory (four of them since deleted with the retired 27B MXFP4 configurations, 2026-12-13; five files and 563 lines remain: the four .rw files below and rewrites.txt) are gfx11-native inner loops or launch choices on units libr3d-bc otherwise builds unchanged; none is a plain bug fix, so each exit is an owned kernel (RUM32 option A: owned file in the component, declared coupling to upstream headers, no copy of an upstream body) or an upstream seam, and each needs a card window for byte and timing parity.
- native/r4d_moe.hip.rw (10 blocks, 240 lines): native E4M3 W4 form for the gfx1100 helper's moe_gemm_w4a8 plus the half-staged activation extent (+1.8 to 2.5 percent on Flash-Next gate_up). Consumers: the gfx1100 MoE helper rows. Exit: upstream extent/form choice (step 1, 5) or an owned gfx11 grouped W4 kernel like libr2d-bc's r2_w4_rows.
- native/r4d_gemm_i8a8.hip.rw (12 blocks) and r4d_gemm_8a8_prefill.h.rw (2 blocks): the unguarded Full form for a ragged token count (100-103 us to 83 us at M 17-31) and the native iu8 WMMA prefill tile (28 to about 246 TFLOP/s). Consumers: the int8 prefill/decode GEMM rows of the 27B q8 and Qwen4 IQ8R configs. Exit: the int8 tile as an owned header in libr3d-bc (the gfx11 counterpart of libr2d-bc's r2_i8_tile.h) behind libr4d's own launch, and the Full guard as an upstream instantiation rule.
- native/r4d_gemm_mxfp4a8_{decode,gemv,tiled}.hip.rw (6+11+12 blocks): native gfx11 MXFP4 inner loops. Consumers: the 27B TP3 q4bc and q6 configurations (qwen27b-tp3-long-q4bc, -q6, -q6bc, -q6bc-fp8, -q6bc, tp3-q6bc). Exit: retire those configurations, or owned MXFP4 tile headers.
- native/r4d_attn_paged_h256_gqa6.hip.rw (6 blocks): the launch-site choice of the native prefill instantiation, read from attn_native through bc_engine_settings_snapshot(). Exit: step 2 (instantiation-option hook), or drop it if attn_native 0 and 1 are equal on the served graph (one A/B on a card).
- rewrites.txt (1 rule): s_wait_storecnt to s_waitcnt_vscnt. Exit: upstream guards the wait by architecture; or the shim's -include layer maps the spelling for gfx11 (a compiler-side macro cannot rewrite an asm string, so this needs the upstream guard).
Order that removes the most lines for the least risk: attn_native A/B (one block file and the engine-settings include), then the MXFP4 trio if the q4bc/q6 configs are retired (3 files, 29 blocks), then the int8 pair, then moe. Nothing here is started; every step needs a leased window.

2026-12-15 census correction (card-free count of the tree, plan review): libr3d-bc carries four native/*.rw files (r4d_attn_paged_h256_gqa6.hip, r4d_gemm_8a8_prefill.h, r4d_gemm_i8a8.hip, r4d_moe.hip: 93, 70, 156 and 240 lines) plus rewrites.txt (4 lines): five files, 563 lines. The earlier seven-file (956 lines) and eight-file figures predate the 27B MXFP4 retirement and the D3-2 row deletions; no other component carries a .rw file or a rewrites.txt (libr2 is deleted, libr2d-bc and libr4d-bc have none).

2026-12-22 (AEDT): superseded, merged into RUM32.

## Change Log

- 2026-12-07T13:05:38.872511+00:00 (created-by): Created by bigcherry-2
- 2026-12-07T13:05:52.896064+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-07T14:29:58.148231+00:00 (updated-by): Updated: section:steps
- 2026-12-07T14:30:06.223086+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-07T18:56:43.039837+00:00 (updated-by): Updated: section:notes
- 2026-12-07T23:10:50.343417+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:31:28.184140+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:31:33.944843+00:00 (state-transition): State: pending → superseded
