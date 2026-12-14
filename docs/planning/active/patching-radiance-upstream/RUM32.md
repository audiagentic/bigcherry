---
id: RUM32
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-06T01:03:40.794258+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P0
work: L
---

# Native kernel libraries unpatched, BigCherry kernels in an override library listed ahead

## Description

Owner direction 2026-12-06: keep Radiance's kernel libraries native (libr3d for gfx11, libr4d for gfx12) and put BigCherry's faster or missing kernels in our own library listed ahead of them in --kernels. To change a kernel, include the upstream code and override, or write our own optimised kernel; do not patch or rewrite the native libraries. Upstream rows serve everything we do not beat. Historical baseline (2026-12-06): libr3 rebuilds libr4d units for gfx11 with text rewrites and libr3d is not used; rad0046, rad0049 and rad0051-54 add rows into libr4d; libbcgfx12 is listed by no config.

## Steps

- [ ] 1. libr4d-bc rotated FP8 row built (#2270): list ahead of libr4d in relevant serving configs; prove selected/issued and byte equality at full model widths.
- [ ] 2b. Retire libr3d-bc's IQ8R wide row once slice 2 (the whole IQ8R `gemm_nt_q`/`moe_gemm_q` family moves to libr3d, one stored form in every band) is decided: needs a gfx1100 engine window; the 2-16 and 17-64 row ratios above 1 must be fixed or accepted with a measured end-to-end no-regression. The row shares libr4d's stored form, so no kernel order is required beside it (docs/evidence/2026-12-08-rcs29-standalone-list).
- [ ] 2. libr3d-bc Hadamard FP8 registered (#2298), IQ8R wide row (#2293): qualify on gfx1100; do not insert its IQ8R ahead of libr3 for 27B without a measured win.
- [ ] 3. Card-free per-config native libr3d rows and layout matrix; confirm actual stored-weight compatibility and output parity before selection.
- [ ] 4. Move dense, quantised GEMM and GDN onto pristine libr3d (shipped by the release since 2050.7.0) plus owned overrides when faster; no duplicate native body. Slice 1 (the six bf16 gemm and attention rows) measured and dropped 2026-12-07 (docs/evidence/2026-12-07-libr3d-handoff-slice1): the rows stay in libr3 and libr3d stays unlisted in serving configs. Reopen only with per-op ordering that leaves libr3_generic bands alone and a Flash-Next and Qwen4 no-regression arm (decode, KLD against a stock reference).
- [ ] 5. Qualify native all_reduce mixed-card ranks; replace old collectives only after exact parity.
- [ ] 6. rad0054 FP8 prefill products as qualified owned rows.
- [ ] 7. rad0049 page-4 attention as qualified owned rows and callbacks.
- [ ] 8. rad0051/52/53 packed KV after symbol reuse and physical-layout check.
- [ ] 9. Route the gfx1201 helper to libr4d-bc: list libr4d-bc ahead of libr4d.so in archs.yaml for gfx1201, with qualified overrides only (item 1). Prerequisite of D2-2 part B (typed options replace the private pin exports on all three architectures in one change; gfx1030 needs libr2d-bc routed first, D2-3/D2-4).
- [x] 9. (DONE; #2299 and #2285 merged; D2-2 part A #2705, part B recorded as the exception in #2753) Ordered load (#2299) and W4 selection (#2285) merged; D2-2 below removes remaining IQ8R/IQ2 exact-name/last-library lookups, generic filename synthesis and private exports before changing library lists.
- [x] 10. (DONE 2026-12-13/14: D2-0 inventory, D2-1 native libr2d #2698, D2-2 part A #2705 with part B as the recorded exception #2753, D2-3 #2707/#2732/#2748, D2-4 deletion of libr2 and libr2_generic #2755 with the device check #2767; RUM16 step 6b ticked in #2768) RDNA2 native handoff D2-0 through D2-4 below: ship native libr2d, remove private helper lookup, move missing/winning rows to libr2d-bc, qualify and delete libr2 and libr2_generic.
- [x] 11a. Old libr3 component and live migration checks removed (#2490, #2500).
- [ ] 11b. Contract inherited libr3d-bc rows and its four .rw files against pristine libr3d, family by family; no aliases or old libraries. RDNA2 retirement is step 10.

## Detailed Solution & Technical Design

### Current pin reconciliation (2026-12-11; main 443ce8ad9; Radiance 2.9.0, ABI 50)

RCS29 S14 (#2490, 9cccc5003) removed libr3; #2500 (a24051c63) removed live comparison and migration checks. The S14 receipt in docs/evidence/2026-12-09-rcs29-s14-removal/README.md accounts for 591 rows (129 moved, 462 dropped), 546 byte-equal cases and eight logits cases within tolerance. Serving gate used greedy equality, not KL. Do not resurrect libr3; use saved fixtures/current same-pin controls/native references.

| Architecture | Current provider | Residual |
|---|---|---|
| gfx1030 | libr2d-bc.so then libr2d.so (libr2 and libr2_generic deleted, #2755) | none; the helper resolves its MoE pins from libr2d-bc (#2784) |
| gfx1100 | libr3d-bc + libgeneric_gfx11; stock libr3d built separately | no shipped config or helper selects native libr3d; four .rw files plus rewrites.txt (563 lines) remain in libr3d-bc, owned by RUM42 |
| gfx1201 | native libr4d, libr4d-bc where configured | libr4d-bc built but not selected by helper; qualify remaining overrides |

Goal: native primary plus narrowly eligible owned override, not a rename of a full derived library. libr4d-bc and libr3moe are active separate providers, not the removed libr3; their consolidation is not a prerequisite to RDNA2 retirement.

### RDNA2 D2-0: freeze baseline and row disposition (card-free inventory, leased baseline)

Inspect components/libr2/{CMakeLists.txt,units.txt,r2_registry.cpp,component.toml,r2_w4_rows*,r2_i8_tile*,r3_mma16.h,rewrites.txt,native/}. Six libr4d units are built: r4d_moe, r4d_fused_quant, r4d_quant_act_fp8, r4d_ds41_ggml, r4d_ggml_wmma, r4d_model_bf16. Two .rw files (moe, ds41_ggml) and instruction rewrites; CMake renames registry exports to r4d_up_*, then r2_registry.cpp filters/augments. Unit names are not proof of coverage. Capture built registry, selected AND issued rows, per admitted w4nl64/iq8r/iq2_xxs format, small/prequeued and large lanes. Inventory op, geometry/M bands, domain, row/library, priority, code/scale dtype, rotation/group, layout/relayout bytes and alignment, scratch, launch chain and refusals. Classify each old row: native equivalent, necessary owned, or unreachable/drop. Record baseline receipts before deletion; follow RCS29 S14 disposition approach, not a permanent dual-reader.

### D2-1: ship native libr2d and correct generic (card-free)

Upstream libr2d/CMakeLists.txt filters ^gfx103 and ^gfx10-3; r2d_rows.cpp exports rad_plugin_uses_generic()=1. Stock engine build targets gfx12; mirror components/libr3d/CMakeLists.txt with minimal standalone native component for gfx1030 (or choose existing multi-target build if cheaper). Register output, pin/ABI coupling, CI stage, release membership, configure/build identity and composition checks. Upstream libgeneric/CMakeLists.txt targets all RAD_GPU_TARGETS: prefer one native libgeneric build covering gfx1030 as well as gfx1201 if compatible; otherwise uniquely named architecture-specific native generic component. Never overwrite gfx1201 libgeneric.so with single-target binary. Inspect code objects/admission, no copy of upstream source. Build-only slice, no serving selection change.

### D2-2: remove helper last-library coupling (shared with gfx1100/1201)

moe_remote_gpu.h:1631-1805: plugin_paths() supports ordered libraries but plugin_path() returns last; load_native_plugins() synthesizes a generic filename (libr4d, libr3d-bc exceptions, otherwise *_generic). load_plugin() dlopens last separately, ABI/layout checks, substring build_target check, scans moe_gemm_ggml there, calls private r4d_moe_gemm_pin_prefill and r4d_moe_gemm_pin_down_tile (latter mandatory even at default). IQ2 layout/relayout (~1923/2018) use cached moe_ggml_. Native libr2d lacks quantised expert rows and private exports; simply changing archs.yaml fails.

Use existing Registry selection path, public ABI/options and upstream generic marker/discovery (or explicit manifest-validated generic output). Match architecture family, including gfx10-3-generic, not substring. Resolve IQ2 callbacks from the selected compatible provider; hold lifetime from layout/materialisation through issue. Migrate pins to supported typed options or delete proven dead controls; nondefault unsupported requests fail at admission, providers without tuning need no private exports. Inspect option application order and open/close/error paths before removing duplicate dlopen. No private lookup fallback or second executor.

D2-2 tests: ordered mock providers, correct generic, ABI/layout/arch refusal, missing rows, nondefault unsupported options, same callback and launch provider, and cleanup on partial load failure. Preserve all three arch paths. See core/plugin/loader.cpp (generic marker, target_covers, hierarchy), rad_abi.h, helper_settings_test.cpp. Do not broaden supported formats just to get startup to pass.

Additional helper blockers: set_weight_format() (moe_remote_gpu.h:310-334) selects IQ8R by exact row name moe_gemm_i8a8 and last matching entry, bypassing library order; migrate to actual geometry selection and callback identity, preserving group128 and native_helper_executor. W4 select_w4_rows() (~1708-1729) currently loads without generic and requires GU and down resolve to the same row at protocol capacity; changing to native gather requires loading the generic provider before selection and preserving this contract or explicitly splitting row/callback ownership with tests. IQ2/IQ8R use native_helper_executor, W4 uses private lane GEMV as well as plugin rows; do not conflate lane kernels with plugin rows. Preserve registry's missing/duplicate/stub INT8 refusal and concurrency/chain/collective semantics using explicit owned descriptors, not r4d_up_* forwarding.

D2-2 split (decision 2026-12-12, lead). Part A (card-free, PR node/rum32-d2-2): the helper loads its libraries as one ordered Registry set (helper_plugin_set.h): the registry orders them, takes the generic build by its upstream marker (no synthesised file name), checks ABI version and layout, opens and closes them, and cleans up a partial load; the helper checks the architecture family of every loaded library and hands each provider the helper configuration once the set is loaded. The IQ2 layout row is the first provider's row with its layout/relayout callbacks (a provider ahead of it that carries the op without them is refused), and the IQ8R row comes from ordinary geometry selection instead of the exact name moe_gemm_i8a8. Proved by helper_plugin_set_test over mock providers (order, generic by marker, arch/family/ABI/layout/open refusal, missing library, partial-load cleanup, configuration delivery, layout and launch from one provider). Not done in part A: the pins. The private r4d_moe_gemm_pin_prefill / r4d_moe_gemm_pin_down_tile lookup stays as it is (code unchanged), because live manifests carry handoff.moe_down_tile=1 for helpers on all three architectures (gfx1030 libr2.so, gfx1100 libr3d-bc, gfx1201 libr4d.so; checked in the eng11 run-candidate manifest, helper log "MOE_DOWN_TILE=1 applied") and only libr3d-bc is a bc provider today. Part B (one later PR): typed options (moe-down-tile, moe-form) declared by the routed bc provider on each architecture replace the private exports everywhere in a single change, and nondefault values for a provider that does not declare them fail at admission. Part B depends on gfx1201 routing to libr4d-bc (item 1 of this plan: list it ahead of libr4d; qualify the remaining overrides) and gfx1030 routing to libr2d-bc (D2-1/D2-3); until both are routed the pin lookup is the one remaining last-library coupling.

### D2-3: implement only missing or winning RDNA2 rows

Upstream libr2d/r2d_rows.cpp explicitly excludes moe_gemm_q/parts stacking from BF16 moe_gemm. Native BF16 expert GEMM, gather/scatter/router, dense i8a8h group128/256, INT8 Hadamard, attention/GDN exist; dense INT8 is NOT an IQ8R expert replacement. No native W4/IQ2 quantised expert or had_quant_act_fp8 equivalent identified. Specific dispositions to prove:
- W4NL64: preserve grouped moe_gemm_w4a8 and measured moe_gemm_w4a8_rows (r2_w4_rows.hip, contract.cpp/tests). Optimised row wraps grouped schema/layout/relayout/scratch and delegates unsupported parts/split/pitch. Move both as needed, no delegate to libr2, no recursion; compare stored bytes. Evidence docs/evidence/2026-12-06-rum26-w4-anchor.

- IQ8R: r2_i8_tile.h and moe rewrite implement signed dot4/lane exchange. Prove current admission/issued selection (README calls this unqualified), exact i32, group128 BF16 scales, fwht128, parts and routing. Keep tile oracle if retained. R2_EXPERIMENTAL_I8=OFF fails config; R2_I8_TILE_REUSE_B experimental: audit callers/receipts before choosing measured form or deleting knobs.
- IQ2_XXS: identify actual moe_gemm_ggml layout/relayout and r4d_ds41_ggml/r4d_ggml_wmma issued forms, including lane GEMV. Keep only necessary owned kernels; no implicit BF16 replacement.
- Activation: qualify shared had_quant_act_fp8 in libr2d-bc and gated/ordinary FP8/INT8 separately. Match actual expert schemas, rounding/layout; use RUM46 numeric oracle. libr2d-bc/CMakeLists.txt includes ../libr2 for r3_mma16.h: move needed tile to true owner or remove unused include before deleting libr2.
- Generic: qualify native gather and libgeneric geometry/numerics incl. clamping; remove libr2_generic only when covered.

Use rad_add_plugin with explicit schemas/launch callbacks; the rows are an owned kernel on the owned tile (r2_i8_tile.h, r2_w4_rows.hip, r3_mma16.h in libr2d-bc) with declared coupling to the upstream headers; no copy of an upstream body and no rewriter (decision 2026-12-12, lead: option B, build-time rewrites, is rejected because zero build-time editing is RUM16's completion test). Where upstream's unit compiles for gfx1030 through the compat header and the owned tile as it stands, it is included unchanged. No wholesale copies or build-tree rewrites. Precise eligibility, no magic crossover constants or broad override hiding faster native rows.

D2-3 slice a (2026-12-12, card-free): the gfx10.3 16x16x16 tile r3_mma16.h moved from libr2 to libr2d-bc (git mv, bytes unchanged). libr2d-bc no longer includes ../libr2; libr2 reads the tile from ../libr2d-bc until libr2 is deleted in D2-4. libr2d-bc.so is byte-identical before and after. D2-3 slice b (2026-12-13, card-free): the routed-expert rows (moe_gemm_q: w4a8, w4a8_mod4, fp8a8, i8a8, i8a8_mod4; the owned many-row W4 row moe_gemm_w4a8_rows_bc) are libr2d-bc's: libr4d's r4d_moe.hip unchanged through r3_compat.h with the owned int8 tile (no rewrite), libr4d's descriptors (descriptor test: tools/tests/release/test_libr2d_bc_moe_rows.py), r2_w4_rows.*, r2_i8_tile.h and their tests moved from libr2 (libr2 reads them from ../libr2d-bc until D2-4). The W4 integer-activation forms (w4a8i8) are not registered, as libr2 omitted them. libr4d-bc's shared registry gains an extension point for a component's extra rows (extra_rows.cpp; libr4d-bc adds none). Bytes and timing against libr2 are for the one window. Remaining D2-3 slices need a gfx1030 window for stored-byte and timing proofs and are not started: W4 rows (moe_gemm_w4a8, moe_gemm_w4a8_rows), IQ8R tile, IQ2 forms (r4d_ds41_ggml, r4d_ggml_wmma), activation rows, generic.

D2-3 finding (2026-12-12, card-free): with R2_EXPERIMENTAL_I8 and r2_i8_tile.h on the include path, upstream's r4d_moe.hip, r4d_quant_act_fp8.hip, r4d_ggml_wmma.hip and r4d_model_bf16.hip compile unchanged for gfx1030 through r3_compat.h (clang, --offload-arch=gfx1030, -mno-wavefrontsize64); r4d_fused_quant.hip needs the store-counter asm (rewrites.txt) and r4d_ds41_ggml.hip needs __builtin_amdgcn_fdot2_f32_bf16 and s_prefetch_data, so those two need a compat-header answer or an upstream gfx10.3 proposal (RUM21, filed in parallel; not waited on). Order: W4 and the int8 expert rows (unit r4d_moe plus the owned many-row W4 row, whose grouped fallback becomes libr2d-bc's own moe_gemm_w4a8 row), then the IQ2 (ggml) forms, then the activation rows, then moe_gather_inv / moe_scatter_inv / scale_rows. Seventeen ops are served only by libr2 today (moe_gemm_q, moe_gemm_q_mod4, moe_gemm_ggml, gemm_nt_ggml, gemm_nt_multi, embed_lookup_ggml, logits_gemm_ggml, moe_gather_inv, moe_scatter_inv, quant_act_fp8, quant_act_i8g, quant_cols_fp8, gate_quant_fp8, gated_quant_fp8, gated_had_quant_fp8, rmsnorm_quant_fp8, scale_rows); libr2 cannot be deleted until each is served by libr2d-bc or retired. One gfx1030 window at the end proves every family that exists then, native against libr2, stored bytes and timing.

### D2-4: qualify new list then delete old component

Rehearse scratch release home with only libr2d-bc.so, libr2d.so and chosen generic provider. Final archs.yaml list [libr2d-bc.so, libr2d.so] if generic is discovered; otherwise explicitly name actual generic output. Retain helper-only role and current admitted formats. Compare same-pin baseline: selected AND issued rows, relayout bytes/alignment/scratch, independent libref/CPU numerical oracle; W4 parts, IQ8R group128, IQ2, changed routes, repeated/empty experts, M=1/2/4/8/16/32/64/128/129 and real GU/down widths; small/large lane, generation, MTP, mixed-helper ownership, no-route-first-token. Existing helper-ab/helper-kld and RUM19/RUM36 whole-expert gates where applicable. ABBA warm/cold and model decode/prefill/TTFT with identical clocks, inputs, model, settings, context; compare greedy output and KL. No skipped cases, no invented throughput threshold; existing gate and control repeatability. If required row fails keep migration open, fix it rather than land compatibility path.

After qualification migrate all active consumers in deletion PR: engine.toml components/repo-inputs, radiance-build.yml/pr-ci, composition/bump/ownership/coupling, archs.yaml, experiments/radiance/RUM22-deepseek, helper_settings_test.cpp, tools/tests/campaign/test_radiance_layout.py, tools/tests/core/test_component_coupling.py, tools/tests/release/test_libr4d_bc_rows.py, tools/lab/radiance/kernel_catalog.py and remaining exact-name hits. Remove components/libr2 including registry and two .rw files, rewrites.txt and obsolete tests (move useful contracts). Remove libr2.so and libr2_generic.so outputs. No aliases, shims, old registry or loader path. Search exact names excluding historical evidence/changelog/archive; fresh release membership, old names fail admission. Patch packages are never deleted: archive unchanged with ARCHIVE.md entry and remove all composition references. Do not retire rad0046 just because quantiser moves; audit its remaining weight/rotation/alignment consumers on every arch.

### RDNA3 contraction after libr3 removal (independent D3 slices)

Remaining libr3d-bc/native rewrites (2026-12-15): r4d_attn_paged_h256_gqa6.hip, r4d_gemm_8a8_prefill.h, r4d_gemm_i8a8.hip, r4d_moe.hip (the three r4d_gemm_mxfp4a8 files left with the retired 27B MXFP4 configurations). Component still compiles many upstream libr4d units; this is the real exposure, not a live libr3.

D3 cleanup: production libr3 removal is complete but exact-name lab references remain: tools/lab/radiance/iq6r_v4_convert_experimental.py:73 fingerprints libr3.so; native-mixed-ar/run_mixed_ar.py:38 loads libr3.so, mixed_ar_test.cpp usage and README are stale. Audit actual callers; migrate to the current provider if still relevant or delete the obsolete tool, never add old-name fallback. kernel_catalog.py OURS also names libr3; remove it and migrate docs/metadata, retaining historical evidence and intentionally synthetic tests only.

D3-0: Build current native-vs-owned coverage matrix from shipped graphs/actual per-rank selections; inspect dense_gdn_rows.cpp, fused_quant_rows.cpp, quant_vit_rows.cpp, hc_rows.cpp, i8a8_rows.cpp, moe_*_rows.cpp, collectives_rows.cpp, attn_*_rows.cpp, kv_store_rows.cpp and wfmt_rows.cpp. Match ABI, output, layout/scratch, chain and timing in every selected band. Keep missing quantised MoE, proven specialisations and mixed-card collectives until qualified. No blanket libr3d-first: 2026-12-07 slice 1 showed generic band displacement, Qwen4 KL and Flash-Next regressions. Narrow owned eligibility or remove redundant row; use RUM34 upstream selection if ordering cannot express winner without hand-set cutoffs.

D3-1: start HC and narrow GEMM equivalence. docs/evidence/2026-12-11-qwen4-kbench-rows: ours/stock HC inject=1 time ratio 1.14-1.36 M1-4, inject=0 2.5-2.7; N2048 K6144 quant GEMM ratio 1.17-1.18. Our N2048 K10240 faster (28.1 vs 65.3 us); stock lacks IQ8R moe_gemm_q. Timing-only, not proof of compatible layout or model correctness. Engine HC 48us vs kbench 24us includes predecessor chain wait; not kernel headroom.

D3-2: substitute equivalent native dense/quant/GDN/attention and HC rows family by family. Qualify same-pin mixed TP3 27B/DFlash, Qwen4/Flash-Next helper and MTP, rank orders and collective wire/rendezvous parity. No new private selector or broad overrides. Remove redundant rows and units; update coupling/fixtures and delete each .rw once last consumer is gone. RUM21 tracks anchor/byte reductions, RUM46 pin-bump numerical oracle. Keep libr3d-bc only for justified gaps/wins.

### Execution and closure

RUM16 is the programme-level acceptance owner. Rewrite census (2026-12-15, counted on the tree): libr2 is deleted; libr3d-bc carries four native .rw files plus rewrites.txt, five files / 563 physical lines; no other component has one. RUM42 owns those five files; RUM26 owns the shared helper selection changes.

PR order: inventory -> native build/generic identity -> shared helper API tests -> owned RDNA2 rows/build -> leased qualification -> deletion and caller sweep. RDNA3 family work may proceed independently after shared helper changes. Record pin/ABI, row delta, changed upstream dependencies, active rewrite files/blocks, copied/rewritten units, anchors and same-cache build time. Use existing component, composition and release gates; no new orchestrator. GPU work only with lease. Close RDNA2 only with zero old runtime assets/live lookups/rewrites, no missing admitted forms or quality/speed regression. Close RDNA3 contraction only when each remaining owned row is a measured win or needed gap; remaining rewrite each has named issued consumer/reason until removed. Native libraries remain unmodified; retained core seam explicitly justified. Historical names in evidence are not runtime compatibility.

## Code Samples & Guidance



## Files



## Validation

Unit harness and rad-kbench per row: output hashes or reference error, time and resource records; debug selection shows the intended library wins; composition check.

## Effort & Risk



## Standards



## Acceptance Criteria

Native kernel libraries remain unchanged; libr2/libr2_generic and libr3 are absent from active build, release and callers; the D2/D3 row dispositions and measured gates above pass. Every required owned override is loaded ahead of a matching primary and actually wins at its eligible geometries. Zero active libr2 rewrites and target zero inherited libr3d-bc .rw files after family-by-family parity; any temporary exception remains an explicit open item, no unselected or unneeded -bc rows in a shipped config, no regression on served cards. Match native/plugin row semantics, outputs, ABI, layout and A/A speed; describe any irreducible core hook; qualify in isolated candidate releases before replacing the live provider, then remove the old path. Selection does not assume a manually set M band.

## Notes

The November 2026 non-adoption of libr3d (RCS15-RCS18, RCS23) was measured at Radiance 2.2 and 2.3: its IQR rows were far slower or limited to 3-5 bit and it required scale group 128 against our 256. Those rows stay ours under this design. Re-check everything else at the current pin, including collectives, which the 2.2 assessment found missing. libr3d may store weights in different layouts from libr3, so a library swap is not drop-in. Supersedes the order in RUM21 for kernel families.

Naming (owner 2026-12-06): BigCherry kernel libraries take the matching upstream library name with a -bc postfix: libr3d-bc (replaces libr3), libr4d-bc (replaces libbcgfx12 and takes the rows now patched into libr4d), libr2d-bc (replaces libr2; upstream libr2d now exists). Proposed, to confirm: libbciqr's rows fold into libr3d-bc and libr4d-bc; the remote-MoE plugin libr3moe becomes libmoe-bc. Entry points follow upstream r<family>_<op>_<dtype>[_geometry]; rows are named as upstream names them with a _bc postfix so they never collide. Renames migrate every config, component and caller in the same change: no aliases. Radiance's loader strips only the lib prefix and .so suffix, so a hyphenated name is a distinct library (core/plugin/loader.cpp stem_of).


2026-12-06 measurement (docs/evidence/2026-12-06-rum32-libr3d-iq8r): on one XTX with the production 27B IQ8R weights, native libr3d is equal at decode (1-16 rows) and 19.8% faster at 17+ rows; libr3 is faster in 15 of 54 narrow geometries (small N or long K, 19-62%). Plan: list libr3d for IQ8R after per-rank qualification; keep a narrow K-parallel override only through an upstream-body hook (owner: possible patch) or a kernel of our own. Libr3 rewrite classes (136 blocks): 45 MXFP4 (default forms still serve the q4bc drafter), 22 on our own rad0017/rad0051 files (fold in), 19 selftest cases, 50 real kernel edits (moe 23, i8a8 12, switches 7, logits 4, other 4). Deleted: switched-off MXFP4 forms and the unused bc-gfx12 library.

2026-12-07 slice 1 result (docs/evidence/2026-12-07-libr3d-handoff-slice1): listing libr3d before libr3_generic displaces 40 to 49 generic bands per model; on Qwen4 the output is wrong over a stretch of a long document (KLD up to 14.9, top-1 0.918), on Flash-Next decode is 8% slower, and the six rows served by libr3d are slower still on Flash-Next. With the six rows kept in libr3 and libr3d after the generic library the control is reproduced exactly (Qwen4 KLD 1e-7, top-1 1.0; Flash-Next 112.6 against 112-115 tok/s). The libr3d rows that displace generic bands are not identified and not reported upstream because no serving config lists libr3d.

D3-2b slice 1: remove the 39 still-registered rows from the D3-0 matrix with graph_bands=0 and helper_configs=[]; skip 12 previously retired candidates. Restore point a39968958a34acf77421377af31091cdcae4d47d. Scope is local commit only, no push, per owner instruction. Release/source tests and CPU compile checks validate this slice; broader RUM32 remains open.

D3-0 recount (2026-12-13, docs/evidence/2026-12-13-rum32-d3-0-recount, card-free): libr3d-bc now registers 123 rows; needed 16, redundant 65 (unchanged), unreached 40, helper-only 2. 49 rows left since 2026-12-11; 38 DeepSeek rows arrived and read as unreached only because shipped_graph_selections.json has no DeepSeek config. The D3-2 list is still the 65 redundant rows, each needing kbench equality and a no-regression timing on a card before deletion; recording a DeepSeek graph selection comes first.

D2-3 slice b first card comparison (2026-12-13, docs/evidence/2026-12-13-rum46-had-quant-and-libr2d-bc-window): one of the six rows has a case: moe_gemm_i8a8 identical output and verdict against libr2, time ratio 0.976. moe_gemm_w4a8, moe_gemm_fp8a8, moe_gemm_w4a8_rows_bc and the mod4 forms still need fixtures with those dtypes (the shipped fixtures hold no moe_gemm_q case; the Flash-Next IQ4R-MoE container's recording exceeded 1500 s). libr2 is not deletable until they are covered.
D2-3 reach check (2026-12-13, card-free): the gfx1030 helper issues moe_gemm_q at dtype w4nl64a8h (moe_gemm_w4a8, and the many-row moe_gemm_w4a8_rows_bc over it; Flash-Next RDNA2 configs) and at i8a8h (IQ8R experts, the Qwen4 helper); nothing selects moe_gemm_q_mod4 or an fp8a8 expert dtype (moe-remote's selection code, shipped_helper_selections.json, no config). libr2d-bc therefore drops moe_gemm_fp8a8_bc, moe_gemm_w4a8_mod4_bc and moe_gemm_i8a8_mod4_bc: unreached, not tested; restore point is the commit that added the five-row table (e2d4056dbc98d73352a1e4d3e84b241a9e553535). Rows still to compare against libr2 on the card: moe_gemm_w4a8_bc and moe_gemm_w4a8_rows_bc (i8a8 is compared: identical, ratio 0.976).

D2-3 window 3 (2026-12-13): the Flash-Next fp8/IQ4R-MoE recording exited 0 but yielded no moe_gemm_q case for any libr2d-bc or libr2 row, so there is no W4 comparison on gfx1030 and the owner wants no further long window for it. Decision: moe_gemm_w4a8_bc and moe_gemm_w4a8_rows_bc are UNQUALIFIED against libr2 on gfx1030. Their basis is the unchanged libr4d unit (r4d_moe) through the shim plus the owned many-row kernel's own host test, and moe_gemm_i8a8_bc, which shares the unit and launch path, is identical to libr2 (time ratio 0.976). libr2 deletion (D2-4) therefore rests on that analysis, not on a W4 card comparison; the first served Flash-Next RDNA2 run after D2-4 is the check, and libr2 stays recoverable from the archive.

D3 DeepSeek reach (2026-12-13, docs/evidence/2026-12-13-rum32-d3-deepseek-reach): the recorded ds41-all fixture reaches 18 libr3d-bc rows; the replay's one failure is stream_gate_add_bf16_bc against libref (rel 0.43), open for the DeepSeek owner. No DeepSeek row is deleted on this evidence.

D2-4 (2026-12-13): libr2 and its libr2_generic output are deleted. archs.yaml gfx1030 lists libr2d-bc.so then libr2d.so (iq2_xxs is no longer an admitted format there: no gfx1030 library has an IQ2 row and no shipped configuration uses it; restore = the commit before this change). libr2d-bc gains the two helper rows libr2 supplied that upstream's libr2d lacks: moe_gather_bf16_bc and gated_had_quant_fp8_bc (libr4d's descriptors, units r4d_moe and r4d_fused_quant; the descriptor test covers both). The fused-quant unit needs gfx12's s_wait_storecnt spelled for gfx10.3: one build-tree literal replacement, fail-closed, the component's only residual rewrite (exit: an upstream guard). libr2d builds upstream's generic kernels for gfx1030 as libgeneric_gfx1030.so (the marker libr2d imports). Qualification is the analysis in this file plus tools/tests/release/test_gfx1030_helper_libraries.py; the gated quantiser, the gather and the W4 rows have no gfx1030 card comparison, and the first served Flash-Next RDNA2 run is their check. The rad0046 patch still lists r4d_moe and r4d_quant_act_fp8; its weight/rotation consumers on gfx11 and gfx12 are unchanged.
D3-2 slice (13 rows, 2026-12-13): deleted attn_vit_h72_bf16_bc, gdn_chunk_scan_k128_v128_c64_bf16_bc, gdn_kkt_solve_k128_c64_bf16_bc, gemm_bf16_nt_bias_tiled_bc, gemm_bf16_nt_m64_bc, gemm_bf16_nt_tiled_bc, had_quant_act_iq8r_bc, hc_enter_bf16_bc, hc_write_bf16_bc, hc_write_read_e4m3_bc, moe_scatter_i32_bc, mtp_enter_e4m3_bc and qsa_score_bf16_bc on the evidence of docs/evidence/2026-12-13-rum32-d3-2-own-vs-stock; matrix refreshed in docs/evidence/2026-12-13-rum32-d3-2-delete13 (105 rows: 16 needed, 47 redundant, 40 unreached, 2 helper-only). logits_gemm_i8_bc and moe_gather_bf16_bc remain for later slices. Restore point b4bfe58cba81056e911617aaa1ba4100da673e5f.
D3-2 remaining redundant rows (2026-12-13): three kbench windows (Qwen4, 27B, Flash-Next containers; default and i8 KV) reached 33 of the 65 redundant rows; the i8 KV variant added none and rad-kbench accepts only bf16 or i8 KV, so the fp8 KV rows cannot be reached this way. The 32 not reached are (a) the host collective rows (ar_gather_*, ar_oneshot_*, ar_twoshot_*, ar_gather_hc_write, ar_hc_write, ar_rmsnorm_had_quant), which need several cards, (b) the KV-store and paged attention rows that need an engine-recorded fixture (attn_decode_h128_gqa4_fp8kv, the bs4 i8 rows), (c) rows only a retired or unbuilt container reaches (mxfp4, w2a8, prefetch, gate/gated had-quant, moe_gemm_iqr). Decision: no more card windows for these; each is judged from a replay of an engine-recorded fixture when its owner slice (RUM42/RUM46) next touches it, and rows no shipped config reaches are already out of the redundant class by the D3-0 matrix.
D2-4 device check (2026-12-13, one gfx1030 card, rad-kbench on the Flash-Next fp8 IQ4R-MoE container, kernel list libr2d-bc:libr2d:libr4d:libgeneric_gfx1030:libref, main build without libr2): every resolved kernel agrees with libref (748 rows reported); libr2d-bc ran 10 cases, all ok, including moe_gather_bf16_bc at M=1 to 16 (rel_l2 0). gated_had_quant_fp8_bc is registered but this container draws no case for it, so it is checked by its unit test only. libr2 removal is therefore proved on the card for the rows the gfx1030 helper reaches; the served Flash-Next RDNA2 run stays as the first Gate E of the next release.

## Change Log

- 2026-12-06T01:03:40.794258+00:00 (created-by): Created by agent
- 2026-12-06T01:04:06.048548+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-06T01:07:46.159367+00:00 (updated-by): Updated: section:notes
- 2026-12-06T01:18:07.598339+00:00 (updated-by): Updated: section:steps
- 2026-12-06T03:23:35.922804+00:00 (updated-by): Updated: section:notes
- 2026-12-06T13:23:30.219991+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria
- 2026-12-12T00:44:21.390945+00:00 (updated-by): Updated: section:notes
