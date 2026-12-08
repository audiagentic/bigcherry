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



2026-12-07 execution record (libr3 retirement, serial slices; configs stay on libr3 until the S13/S14 cutover). Merged: seams (#2366, #2370), libgeneric-gfx11 (#2371), bc-iqr host hooks (#2373), libr3d-bc standalone shim (#2374), logits_gemm_i8_bc (#2376), shared r3_rewrite.py at engines/radiance/rewrite (#2377), i8a8 unit and its 8 rows in libr3d-bc (#2379), this slice: bc-iqr compiles the 8-bit GEMM helpers and keyed counter pool itself (no dlsym, no libr3 include; shim moved to engines/radiance/shim, shared with libr3d-bc).

S14 checklist, pending duplicates (kept equal by guard tests and unit-sharing.toml until libr3 is deleted): (1) libr3/native/r4d_gemm_i8a8.hip.rw (12 blocks, 156 lines) and r4d_gemm_8a8_prefill.h.rw (2 blocks, 70 lines) are copied in libr3d-bc/native with the shim rename (test_i8a8_unit_in_libr3d_bc.py); the prefill-header copy is deleted when the last of moe_iqr and gemm_fp8a8 moves, the libr3 copies go with libr3. (2) r4d_dt16.h.rw stays with the attention units; the RAD47 MXFP4 skinny-row priority goes with the MXFP4 move as a registered row value (A). (3) libr3's r3_compat.h/r3_mma16.h/r3_e4m3_f16.h stay until the last libr3 unit moves; each moved unit compiles through engines/radiance/shim.

S13 checklist addition: for every libr3d-bc row compare rad_kernel_concurrent and rad_kernel_chain answers with the libr3 (libr4d) or libr3d row it replaces, card-free from the plugin; a moved row carries the replaced row's answers (a missed answer cost 5.5 percent decode on the 27B at the i8a8 move). Today: the i8a8 rows carry libr4d's (concurrent 1, chain 2 for nt_m16, multi_m16, iq8r_nt_m16); logits_gemm_i8_bc is concurrent 1 and chain 0 (upstream's row has no chained form, libr3's answered 2); the IQ8R halo tile, the E4M3 quantiser and hc_read answer 0 (libr3 answered 1 for the first two) and need their own measurement before listing libr3d-bc ahead of libr3 in a served config. Also check every moved unit exports its rad_plugin_freed state hooks (libr3d-bc's export map hid it until this slice).

B value audit (follow-up, one line per statement-level rewrite group the i8a8 and prefill rules carry, each with the measured benefit it must justify or be dropped): token guard (kept always; scalar compare per staged row; benefit from the M17-31 measurements, VTP37-era notes); accumulate-once (int32 sums kept in the gfx11 layout across a scale group, one cross-lane fold per group instead of per WMMA; benefit from the gfx11 shim acc-once measurement); lookahead occupancy model (kDropAhead_gfx11_bc from kVgprFilePerSimd/live/ring registers, VTP37-derived: drops the lookahead ring where it would lower waves per EU); activation fragment (rows built directly in the gfx11 layout, no per-WMMA lane exchange); accumulator layout (the K-loop accumulates in the native gfx11 layout and converts once). No hand-picked constants: kDropAhead_gfx11_bc is derived from the arch register file and the kernel's own register estimates, documented as VTP37-derived.



B value audit, evidence pointers (these replace the loose source names in the audit above; paths under docs/evidence/): (1) token guard (always kept, narrow tile at 17-31 tokens): 2026-11-15-vtp37-narrow-gemm-ragged-m, M 17-31 137-140 -> 125-127 us on 11264x5120 and 100-102 -> 83-84 us on 5120x5120 (M 17-31 now costs what M 32 does), at a cost of about 2 us (5 percent) at M <= 16 on the smallest shape. (2) accumulate-once (int32 sums kept in the gfx11 layout per scale group, converted once): 2026-11-24-vtp37-kpar-acc-once (1,245 selftest checks, byte identity) and 2026-11-24-vtp37-kpar-acc-once-ab (serving ABBA, 6 streams 39.37 -> 35.79 ms/step, -9.1 percent; 8 streams 39.06 -> 36.44, -6.7 percent); the same pattern in other units: 2026-11-24-attn-decode-acc-once (per-launch gain table), 2026-11-24-logits-acc-once with 2026-11-24-vtp37-logits-acc-once-ab (near the noise floor by design; ABBA arm means 31.28/31.22/31.28/31.52 then 31.47/30.08/30.35/30.53 ms/step, no claimed gain), 2026-11-24-vtp50-iqr-acc-once and 2026-11-24-vtp57-vocab-head-acc-once for the IQR and vocab owned copies. (3) lookahead occupancy model (kDropAhead_gfx11_bc, derived from the gfx1100 register file and the body's own register types): 2026-11-24-vtp37-kpar-lookahead, IQ8R -4.6 to -16 percent at 17-32 rows (gate_up M24 97.3 -> 92.5 us, down 58.1 -> 53.8 us) and -1 to -9 percent at 1-16 rows, I8A8 neutral within 1 percent; its own acceptance gate (gain beyond repeat spread on both rows) was recorded as not met and the rule shipped by lead decision, with the A/B in 2026-11-24-vtp37-kpar-lookahead-ab. (4) activation fragment and (5) accumulator layout in the 8a8 prefill tile (r4d_gemm_8a8_prefill.h.rw, 2 blocks): no recorded measurement. The survey 2026-12-07-libr3-retirement-survey only records that the tile serves the hottest cells (gemm_iq8r_tiled 19.8 ms) with no alternative. These two groups are first in line to be dropped at the engine level when the tile moves to owned rows: keep them only if a replay or per-card A/B shows a gain against the stock shim form.



S07 recon and decision (2026-12-07): graph print (debug-graph, one startup each, kernels libbciqr,libr3d-bc,libr3,libr3moe,libref, gpu0+gpu1, no serving). Flash-Next tp2 (qwen3.8-next-flash-hcbf16): routed experts are served by libr3's moe_gemm_w4a8i8 at dtype w4nl64a8i8h (the int8 route; sorted and token operand), the two moe_gemm bf16 rows by libr3 moe_gemm_bf16; no moe_gemm_iqr row and no E4M3 w4nl64a8h (moe_gemm_w4a8) row is selected; dense GEMMs from libr3d-bc (gemm_i8a8_nt_m16_bc 32, gemm_i8a8_tiled_bc 8). Qwen4 IQR-V4 tp2 (qwen4-tp2-xtx-iq4r): moe_gemm_q is served by moe_gemm_iqr (2 rows); dense by libbciqr (gemm_iqr_nt_m64, gemm_iqr_tiled) and libr3d-bc (gemm_i8a8_*). So the 8 statement-level blocks of libr3's r4d_moe.hip.rw (R3_MOE_NATIVE form bits, native kstep, f16 staging, sorted down-decode; measured -6 percent call time, prefill 2,518 -> 2,665 tok/s, decode 91.4/95.6 -> 108.2/108.8 on the older E4M3 route) serve no shipped config: they are NOT moved and are dropped at the cutover (S14), after a harness replay confirms the int8 route. Open question for a later measurement, not now: whether upstream libr3d's moe_gemm_w4nl (same dtype family) matches moe_gemm_w4a8i8 at equal speed. This slice moves libr4d's r4d_moe_iqr unit and its two rows unchanged into libr3d-bc; its four run-map helpers come from upstream libr3d's r3dh_moe_gemm_q.hip (included unchanged, with r3dh_moe_gemv.hip): moe_iqr unit asm byte-identical to libr3's build, moe_blockmap_kernel body identical to libr4d's up to labels, decode-band predicate identical (2T <= 3 n_expert). Rows carry concurrent 1 and chain 2 (libr4d's kChained lists both).



S07b finding (2026-12-07): libr3's rewritten r4d_moe unit is not asm-identical to libr4d's for the int8 route. Card-free per-kernel compare (gfx1100, 185 kernels each): 69 identical (router, scatter, gather, moe_gemm_bf16, run-map, moe_w4_rows, most moe_down_dec); 116 differ: every moe_gemm_q_kernel instantiation (114, including all 58 with I8=true) and 2 moe_down_dec_kernel. Cause: block 7 of native/r4d_moe.hip.rw sizes the activation tile in shared memory as FM * r3_fp8_f16_pitch (room for halves, R3_MOE_AHALF) for every instantiation, so every LDS offset and the register allocation move (largest group segment 55,808 bytes in libr3 against 46,080 in the verbatim unit). For the int8 route, which never uses the half-precision staging, that block is a pure cost; libr3's block 7 buys nothing outside the E4M3 native form. Decision (lead): move the unit verbatim; rule is identical output and no regression, proved by a served Flash-Next ABBA. Also found: the verbatim unit needs libr4d's r4d_cfg_gemm (defined in r4d_rows.cpp), supplied by libr3d-bc's moe_cfg.cpp with libr4d's untuned defaults (wv 1, sk 0, mb 0, npw 1, nt 1; pinned by test). Preprocessed unit contains no r3_moe_settings and no R3_ names.



S07b outcome (2026-12-07), correcting the note above: the libr3 rewrite's larger activation tile in shared memory (block 7 of native/r4d_moe.hip.rw) is NOT a pure cost on the int8 route. Flash-Next ABBA with profile-ops (rank 0, same calls in both arms): libr4d's unit unchanged is 2.3 to 2.5 percent slower per call on the two gate_up projections (token operand, N 768 and N 512: 408.5/409.4 vs 418.4/415.5 us and 628.9/627.5 vs 644.0/646.8 us, replicate spread 0.2 to 0.4 percent) and about 1 percent faster on down (278.0/278.4 vs 275.2/275.8 us); MoE GEMM time weighted by calls is 1.2 percent higher, and decode on short prompts 0.5 percent lower (63.75 vs 63.42 tok/s mean, replicates within 0.05 percent), output bit-identical. By the lead's rule (any shape clearly slower: libr3 keeps the row to S14, no tuning) the int8 MoE rows (moe_gemm_w4a8i8, moe_gemm_w4a8i8_mod4) are NOT moved in S07: libr3 serves them until the cutover, where the same ABBA (evidence 2026-12-07-rcs29-moe-w4i8-ab) is the check. If the cutover keeps libr3's variant, that variant is the larger-tile rewrite on every instantiation, to be carried as owned code at that point, not as a libr3 residue. Moved in S07: moe_gemm_iqr and moe_gemm_iqr_mod4 (#2384). Still libr3-only for Flash-Next: moe_gemm_w4a8i8(+mod4), moe_gemm_bf16, gemm_w2a8_nt. The 8 E4M3-only blocks of r4d_moe.hip.rw (R3_MOE_NATIVE) serve no shipped config and are dropped at the cutover.



S07c (2026-12-08): the int8 routed-experts rows (moe_gemm_w4a8i8, _mod4) move into libr3d-bc (PR #2387): libr4d's r4d_moe.hip through the shim plus ONE block of libr3's rewrite, the activation tile's allocation extent in shared memory (native/r4d_moe.hip.rw; shim helper bcg_moe_act_extent_row). Correction to the earlier survey line that the 8 MoE B blocks are not reached by Flash-Next: block 7 changes the instantiations of every route including int8, and removing it makes Flash-Next gate_up 1.8 to 2.5 percent slower, so the cutover cannot drop it; the other seven blocks serve only the E4M3 native form (no shipped config). A macro on lds_pitch cannot reproduce it (it enlarges the weight tile too: 85,248 bytes of local memory against the 65,536 limit), so it is class B. Proof: all 185 kernels of the unit compared with libr3's (body, descriptor, metadata): 170 identical, every I8 kernel identical, the 15 that differ are E4M3-activation instantiations. Evidence: docs/evidence/2026-12-08-rcs29-moe-w4i8-rows. libr3's copy stays until S14 (unit-sharing layer rewrite:libr3d-bc, guard test equates the block with libr3's). S13 list: the two rows answer concurrent 1 / chain 2 from libr4d's lists. Exit and owner: RUM42 (upstream or engine seams: allocation extent override, settings, moe_cfg.cpp's duplicated defaults). S14 removal list adds: moe_cfg.cpp and the one-block rule file go with the RUM42 seams or are re-pinned as owned.

S08a (planned): prefill attention rows from the patched RADIANCE_SRC tree (the seam is the same patched source libr3 reads; no build-system change), BC_LIBR3_NATIVE and O_R3NATIVE defined once in a shim header (patch owner rad0051), and one owned launcher that reads the attn_native setting through bc_engine_settings_snapshot() (transitional coupling, as libr3 today; exit RUM42 step 2). Rows are chosen by the launcher, not by constraints: the plugin ABI passes settings neither to constraints nor to RadArgs.



S08a (2026-12-08, PR #2389, merged): the int8 and bf16 paged-prefill attention rows (attn_prefill_h256_gqa6_i8, _bf16kv) move into libr3d-bc. The unit is libr4d's r4d_attn_paged_h256_gqa6 plus rad0051's gfx11 native implementation (BC_LIBR3_NATIVE and O_R3NATIVE defined once in shim/bc_attn_native.h, owner rad0051; the r3_-named helpers those headers call are shim/bc_gfx11_attn.h), plus the six launch-site blocks of libr3's native/r4d_attn_paged_h256_gqa6.hip.rw kept unchanged as ONE transitional residue (class B: the instantiation choice lives inside the static prefill_launch template that owns geometry, splits, CHK() and prefill_combine(), so an owned launcher would duplicate all of it). The attn_native setting is read through bc_engine_settings_snapshot(), one call per launch site. Value audit of the residue: kept because the choice lives in a template that owns geometry, splits and combine, not for a measured gain (no attn_native on/off measurement exists; drop it at the engine level if native=0 and native=1 are equal on the served graph). Exit: RUM42 step 2 (plugin-chosen instantiation-option hook upstream retires the launch-site rewrite; a registration-time setting retires the accessor), step 4 for the r3_ helper names. Proof: all 123 device kernels of the unit compared with libr3's build of the same patched tree (body, descriptor, metadata): the int8 and bf16 prefill kernels identical; host 341 of 346 functions identical (rest module ctor/dtor/fatbin/cuid and the inline accessor instance). Tests: row table vs libr4d's descriptors after macro expansion with the DECLARED constraint count, numeric priority fixture, whitespace; the built-plugin test (every row registered with its callbacks, concurrent/chain answers called from the .so, no decode row exposed); rad0051 native branch present in the preprocessed headers. Evidence docs/evidence/2026-12-08-rcs29-attn-prefill. Finding: libr3 has a second attention-relevant rewrite, native/r4d_dt16.h.rw (direct E4M3 to f16 in fp8x8_to_16x4w), which is why the E4M3 rows were not identical in S08a.

Reach correction (2026-12-08): the gqa-6 page-16 attention rows (S08a, S08b) are reachable in NO shipped configuration until the plugin order changes: Qwen4 (the only config that lists libr3d-bc ahead of libr3) selects attn_prefill/decode_h256_gqa8_bs4_i8, which libr3 serves; the gqa-6 models (27B, Flash-Next) list libr3 or libr4d only. The Qwen4 served run of #2389 (5 starts, one text sha across arms) proved only that the new plugin loads and unchanged rows still serve. S13 checklist, explicit: attention rows gqa6/page16 (S08a, S08b) become reachable only when plugin order changes: the rehearsal on 27B tp2 (kv bf16_i8) and Flash-Next must show the selected-row lines from libr3d-bc, both attn_native settings, text identity and prefill TTFT/decode versus libr3 serving, per config.

S08b (2026-12-08, PR #2390): the ten remaining paged-prefill rows (fp8kv, fp8 qk8/pv8/qk8pv8, fp8v4 and k6v4 qk8/pv8/qk8pv8) move. libr3's native/r4d_dt16.h.rw is NOT carried: shim/bc_attn_fp8_f16.h includes libr4d's unchanged r4d_dt16.h and specialises fp8x8_to_16x4w<DT16<1>> with the direct conversion (bcg_e4m3_f16.h, our copy of libr3's r3_e4m3_f16.h, byte-equal by test until S14, with libr3's exhaustive host test). With it all 123 kernels of the unit (prefill and decode) are byte-identical to libr3's, so decode needs no extra rewrite for device parity (S08c). A first form (macro rename and dispatcher) gave the same result and was replaced on review. Gain: RAD53 measured the conversion together with the O_KLATE drop that rad0051 carries (fp8 prefill kernel at 100k keys 25.4 to 10.2 ms at 512 rows, TTFT 100k -30.3 percent); the conversion's own share is not isolated. S14 list adds: libr3's native/r4d_dt16.h.rw and r3_e4m3_f16.h(+test), the second copy bcg_e4m3_f16.h collapses to one.

S08c (planned): the gqa6 decode rows (bc_b16_decode_impl.h) with the S08a/S08b unit already built; S08d (planned): the Qwen4 gqa8_bs4 prefill/decode rows (attn_prefill_h256_gqa8_bs4_i8, attn_decode_h256_gqa8_bs4_i8, attn_decode_ghq_h256_gqa8_bs4_i8, attn_decode_h128_gqa8w_i8), served by libr3 today and reachable on the Qwen4 config where libr3d-bc is already ahead: the first attention slice that can be served-checked on a real configuration (one short Qwen4 window). Recon: which rw blocks and patch headers (rad0049, rad0051-53) they use, A/B classification as before.



Owner decision 2026-12-08 (dropped rows, no regression): unreached libr3 rows may be dropped if every dropped row is documented and a restore point exists; NO regression is acceptable, so ALL libr3 content a shipped config reaches migrates correctly.

(1) Disposition table: docs/design/radiance-libr3-row-disposition.md, generated from tools/tests/release/fixtures/libr3_row_disposition.json. libr3 (stock lane and shipped release) registers 591 rows (the lab whole-expert experiment build adds 14 ggml qk32/qk256 rows that ship nowhere); each is exactly one of moved (73), planned (38, by slice S08e/S09/S10/S11/S12), host-pending (7 collective rows) or dropped (473, PROVISIONAL until the S13 audit covers ALL shipped configs; grouped by family with a reason and likely-reuse/useless). test_libr3_row_disposition (in the lane's libr3d-bc CTest run) fails when the table and the built libr3's row set differ, when a moved row has no libr3d-bc twin or a twin is not moved, or when the document is stale. The classification so far rests on the three graphed configs (qwen4-tp2-xtx-iq4r, qwen27b-tp3-q8, flashnext-tp2xtx); the S13 audit below widens it to every shipped config. Planned rows become moved slice by slice; at S14 only moved/dropped/host-pending remain.

(2) Restore point: before S14 removal an annotated git tag rcs29-libr3-restore on the last commit that contains libr3; to restore a dropped row, check the tag out in a worktree, build its libr3 component, find the row in the libr4d unit that registers it and move it into libr3d-bc like the moved rows (class A first); no archive copy in the tree.

(3) S13 acceptance criteria (migration completeness audit, gates S14): for EVERY shipped config (all engines/radiance/configs/*.yaml, not only the graphed three) a debug-graph selection with libr3d-bc ahead and libr3 present versus libr3 alone: the selected row set maps one to one (each libr3 selection has a libr3d-bc twin selected, or is on the dropped list with a config that no longer ships it); any config selecting a dropped row is a blocker and the row moves. Then a served rehearsal per config, libr3-first versus libr3d-bc-first, both attn_native settings: decode ms/step, prefill TTFT, text hash and KL; no regression means every metric equal or better within the measured noise; any loss is fixed in the row before proceeding. The 27B attention rows' chaining is first exercised for real here; DeepSeek attention rows come back with graph/recon when its config exists (RUM22).

Updated order: CI slice (#2397) -> S08e -> S09 -> S10 -> S11 -> S12 -> collectives -> S13 (audit + rehearsal) -> S14 (tag, atomic removal). Record of the dropped G1 generator: GPT design review req_main_6a45733678ad judged a generator for the row tables worthwhile only at larger volume; it was not built (checked-in tables with the mutation-tested helper stay); revive it if the volume returns. Lesson: the real chain answer is kChained plus the BigCherry KV registry's kBcChained (bc_kv_rows.h BC_KV_CHAIN), found by the reference compare.

S08e part 1 (gqa12 fp8kv rows, docs/evidence/2026-12-08-rcs29-attn-gqa12): reach finding for S13: the only shipped config listing libr3d-bc is qwen4-tp2-xtx-iq4r (gqa8); every Flash-Next config lists libr4d or libr3 without libr3d-bc, so the moved gqa12 rows are not live anywhere today. When a Flash-Next config gains libr3d-bc (S13 rehearsal/cutover) it must be served with these rows and compared. The device-assembly identity of a moved unit is a lab-qualified claim at one pin (tools/lab/radiance/unit_asm_compare.py), re-run after a pin change that touches the unit, the shim or the compiler; it is not a CI guarantee.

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
- 2026-12-07T10:29:24.952446+00:00 (updated-by): Updated: section:notes
- 2026-12-07T10:53:23.857452+00:00 (updated-by): Updated: section:notes
- 2026-12-07T11:36:45.737617+00:00 (updated-by): Updated: section:notes
- 2026-12-07T12:09:14.443260+00:00 (updated-by): Updated: section:notes
- 2026-12-07T12:24:12.210995+00:00 (updated-by): Updated: section:notes
- 2026-12-07T13:06:07.265196+00:00 (updated-by): Updated: section:notes
- 2026-12-07T14:30:24.827183+00:00 (updated-by): Updated: section:notes
- 2026-12-07T19:31:00.854882+00:00 (updated-by): Updated: section:notes
- 2026-12-07T20:58:35.334070+00:00 (updated-by): Updated: section:notes

S08e part 3 (kv_store_fp8, kv_store_page16_b16i8, qk_norm_rope_gate_kv_store_page16_b16i8, docs/evidence/2026-12-08-rcs29-kv-store-rows): class A (identical device assembly for both units, field-for-field row table, all-rows compare); no shipped config reaches them (Qwen4 kv is i8), so no card test. S08e is complete: no planned row remains in the group.

S10 (gate_quant_fp8, gated_quant_fp8, gate_had_quant_{i8g,iq8r}, gated_had_quant_{i8g,iq8r}, rmsnorm_had_quant_iq8r, docs/evidence/2026-12-08-rcs29-fused-quant-rows): class A (identical device assembly for r4d_fused_quant) with one rewrite block, the store-counter wait libr3 also rewrites (RUM42 exit); selection verified in the stacked Qwen4 ABBA.
S11 (router_gemm_topk_scatter_bf16, moe_scatter_i32, moe_gemm_bf16, moe_gather_bf16, docs/evidence/2026-12-08-rcs29-moe-bf16-rows): class A at kernel level (per-symbol device assembly identical for every kernel behind the rows, `unit_asm_compare.py --symbol`; libr3's rewrite of r4d_moe touches only the quantised kernels), over the existing `units/moe.hip`; selection verified in the stacked Qwen4 ABBA.

S12 (hc_enter_bf16, hc_write_bf16, mtp_enter_e4m3, hc_read_bf16, hc_write_read_e4m3, plus hc_read_e4m3_general_bc, docs/evidence/2026-12-08-rcs29-hc-rows): class A through a second, plain-shim build of r4d_hc_bf16 (units/hc_pristine.hip, extern "C" entries renamed `_p`), identical to libr3's assembly for all 512 kernels; the capped copy (hc_read.hip) stays for the Qwen4 n 2048 inject 1 row.
