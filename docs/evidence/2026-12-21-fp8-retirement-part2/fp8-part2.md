# fp8 retirement — part 2 inventory

**Brief:** the fp8-retirement part 2 task (2026-12-21), checked against the primary checkout read-only.
Decision: fp8 KV and fp8-only paths
retired; bf16_i8 (16/8) is the cache format. Part 1 merged as PR #3241 (commit 7790b0950).

Table: `file:line | what it is | used by any shipped config (engines/radiance/configs/*.yaml)? | DELETE or
KEEP and why`. Rows written a few at a time. An int8 or e4m3 row that serves non-KV weights is not fp8 KV
(KEEP, noted). Archived patches out of scope.

## Part 1 (7790b0950) — what it removed

PR #3241 "retire the fp8 prefill modes and V4 KV layouts" (merged 2026-12-20, 50 files, −530/+126):
archived patches **rad0053** (v4 KV layouts) and **rad0054** (attn_prefill_fp8) (→ `patches/archive/`,
out of scope here); deleted the gqa6-fp8 attn rows from `libr3d-bc/attn_prefill_rows.cpp` (−41) and
`attn_decode_rows.cpp` (−11); removed their serving-contract fields (`serving.toml` −9, manifest schema
−5, `serving-fields.md` −1), `model_constant_guard.toml` −6, `recipes.toml` −2,
`naming-exceptions.toml` −20, `unit-sharing.toml` −12, `serving-settings-inventory.toml` −9; moved
`test_radiance_rad0053_54.py` into tests/; trimmed fixtures `libr3d_bc_row_answers.json` (−5),
`libr4d_attn_decode_rows.json` (−76), `libr4d_attn_prefill_rows.json` (−297); added the serving contract
`refresh.py` command. Out of the current config set it also drops the fp8 KV dtype from the shipped
surfaces.

## (a) libr3d-bc rows with fp8 in the name (main)

Config facts: no shipped config uses fp8 KV anymore — `kv-cache-dtype` across
`engines/radiance/configs/*.yaml` is `i8` (flashnext-*, qwen4-*), `bf16_i8` (qwen27b-2xtx, qwen27b-tp3-*,
flashnext-4gpu-bf16i8) or `bf16` (qwen27b-tp3-long-q8-bf16). The qwen27b fp8-variant configs that fed the
fp8 rows at D3-0 (2026-12-13) are gone (#3232); the flashnext fp8-KV bands predate the int8-KV switch
(#3235/#3239). D3-0 per-config bands cited below are from that 12-13 matrix (the fp8 activation rows'
bands survive the switch — the switch is KV-only; the flashnext checkpoint is still
`qwen3.8-next-flash-fp8-iq4r-moe`).

| file:line | what it is | used by a shipped config? | verdict |
|---|---|---|---|
| libr3d-bc/attn_gqa12_rows.cpp:25 | `attn_prefill_h256_gqa12_fp8kv_bc` — kernel row, H256/GQA12/page4 **fp8-KV** prefill | NO — its D3-0 bands (16) were flashnext-tp2xtx/r9700 at fp8 KV; both configs now `i8`/`bf16_i8` | **DELETE** — fp8 KV path |
| libr3d-bc/attn_gqa12_rows.cpp:31 | `attn_decode_h256_gqa12_fp8kv_bc` — kernel row, H256/GQA12/page4 **fp8-KV** decode | NO — same two configs, pre-switch bands (2) | **DELETE** — fp8 KV path |
| libr3d-bc/attn_decode_rows.cpp:58 | `attn_decode_h128_gqa4_fp8kv_bc` — kernel row, H128/GQA4/page16 **fp8-KV** windowed decode (DFlash drafter) | NO — D3-0 bands (10) were qwen27b-* incl. the retired fp8 variants; current qwen27b configs are `bf16_i8`/`bf16` | **DELETE** — fp8 KV path |
| libr3d-bc/kv_store_rows.cpp:29 (array :16–:18, launcher `r4d_rad_kv_store_fp8` :34) | `kv_store_fp8_bc` — kernel row, paged **E4M3 KV-cache** store (description: GLM-5.3 latent attention — not a shipped model) | NO — D3-0 bands (24) were the pre-switch flashnext + qwen27b fp8 configs | **DELETE** — fp8 KV path |
| libr3d-bc/wfmt_rows.cpp:17 | `had_quant_act_fp8_bc` — kernel row, E4M3 **activation** quantiser (Hadamard + per-group codes; not KV) | YES — D3-0: 2 needed bands, flashnext-tp2xtx + flashnext-tp2xtx-r9700 (stock covers 0); the fp8 attention-weight path of the flashnext checkpoint is unaffected by the KV switch | **KEEP** — not fp8 KV: e4m3 activation quantiser serving the fp8 weight GEMMs (upstream's `gemm_nt_q_fp8a8*`/`mxfp4a8*` rows) |
| libr3d-bc/moe_helper_rows.cpp:26 | `gated_had_quant_fp8_bc` — kernel row, E4M3 **activation** quantiser (gated product, helper/remote-MoE path; not KV) | YES (helper-only) — D3-0: helper configs flashnext-2xtx + flashnext-4gpu | **KEEP** — not fp8 KV: activation quantiser on the helper lane |
| libr3d-bc/fused_quant_rows.cpp:58 | `gate_quant_fp8_bc` — kernel row, E4M3 **activation** quantiser, gate-only op (upstream registers no `gate_quant_fp8` op; not KV) | YES — D3-0: 2 needed bands, flashnext-tp2xtx + r9700 (stock covers 0) | **KEEP** — not fp8 KV: activation quantiser; op has no upstream twin at all |
| libr3d-bc/fused_quant_rows.cpp:76 | `gated_quant_fp8_bc` — kernel row, E4M3 **activation** quantiser (gated product; not KV) | YES — D3-0: 2 bands flashnext-tp2xtx + r9700 (stock covers both — redundant band); D3-2 measured own 5–6% faster (min 1.05, median 1.06) | **KEEP** — not fp8 KV; has a measured speed-up over the stock twin |

Supporting build units (keep while the four activation rows live): `component.toml` unit lists carry
`r4d_quant_act_fp8.hip` (upstream-headers, :23), `r3dh_fp8_args.h` / `r3dh_fp8_wmma.h` / `r3dh_fp8_args.h`
(:30–:33) — these serve the fp8 GEMM/quant kernels, not KV. `kv_store_rows.cpp:1–6` header comment and
`registry.cpp:123` comment mention fp8 KV forms — cosmetic, update with the deletion. `hc_rows.cpp:36`
("fp8 twin" of the block input, optional operand) and `collectives_rows.cpp:96` ("ar_rmsnorm_quant_fp8's
bytes") are e4m3 operands of non-KV ops — not fp8 KV.

## (b) patches rad0049 and rad0051

**Dependency chain (from each patch.toml `requires`):**

```
rad0048_abi44_kv_contract
├── rad0049_qwen4exp_e4m3_kv   (active, recipes.toml:33)  — the fp8 KV patch in question
└── rad0050_b16_kv_runtime_contract (recipes.toml:34)     — B16 runtime: RadKVLayout, bf16_fp8/bf16_i8
                                                            kv-cache-dtype, builder/mem/kvbind wiring
    └── rad0051_b16_kv_kernels (recipes.toml:35)          — requires = [rad0049, rad0050]  ← the replacement
        └── rad0052_b16_kv_geometries (recipes.toml:36)   — requires = [rad0051]
```

rad0049's 13 edits (id — file — what it produces):

| # | edit id | file | produces |
|---|---|---|---|
| 1 | q4-native-e4m3-geometry | arch/qwen4exp_fp8/qwen4exp_fp8.cpp | `native_e4m3_geometry()` helper |
| 2 | q4-native-e4m3-declare | qwen4exp_fp8.cpp | declare() rejects E4M3 unless H256/GQA6-12/page4 |
| 3 | q4-native-e4m3-probe | qwen4exp_fp8.cpp | probe() line `out->kv_fp8_ok = native_e4m3_geometry(hd, …)` |
| 4 | q4-e4m3-byte-launch-macro | libr4d/r4d_attn_paged_gqa8.hip | `g8_e4m3_cache()` helper + `#define G8_BYTE_ENTRIES(TAG, ROWB, XOPT)` (renamed from G8_I8_ENTRIES) |
| 5 | q4-e4m3-prefill-check | r4d_attn_paged_gqa8.hip | 1× `!g8_e4m3_cache(a)` dtype check in the prefill shim |
| 6 | q4-e4m3-decode-checks | r4d_attn_paged_gqa8.hip | 3× `!g8_e4m3_cache(a)` dtype checks in the decode shims |
| 7 | q4-e4m3-page4-wrappers | r4d_attn_paged_gqa8.hip | i8 entry rename + `#if G8_BLOCK_SIZE==4 && GQA 12\|6` / `G8_BYTE_ENTRIES(fp8, 512, 0)` / `#endif` |
| 8 | q4-e4m3-rotated-wrappers | r4d_attn_paged_gqa8.hip | i4r/i6r entries renamed to G8_BYTE_ENTRIES |
| 9 | q4-e4m3-byte-launch-undef | r4d_attn_paged_gqa8.hip | `#undef G8_BYTE_ENTRIES` |
| 10 | q4-e4m3-wrapper-declarations | libr4d/r4d_plugin.h | 12 fp8 wrapper decls before the upstream `…_h256_gqa12_i8` line |
| 11 | create-bc-kv-rows | libr4d/bc_kv_rows.h (**new file**) | shared include: `#ifndef BC_Q4_FP8_GEOMS` table (h256_gqa12 + h256_gqa6_bs4, fp8_e4m3), BC_KV_DECLS/ROWS/CHAIN phases, `/* BC_KV_DECL_APPEND */` `/* BC_KV_ROW_APPEND */` `/* BC_KV_CHAIN_APPEND */` markers |
| 12 | bc-kv-row-registry-hook | libr4d/r4d_rows.cpp | wraps the single upstream `kKernels[]` anchor: includes bc_kv_rows.h in all three phases + `rad_kernel_chain` override (chain=2 for the fp8kv decode/store names) |
| 13 | q4-e4m3-host-fixture | tests/arch_test.cpp | `TEST(qwen4exp_native_e4m3_uses_the_page4_attention_and_shared_mtp_group)` |

**Which of rad0049's edits rad0051 needs** — rad0051's own patch.py anchors that target rad0049-produced text:

| rad0051 edit | file | anchor (rad0049 output) | needs rad0049 edit |
|---|---|---|---|
| b16-register-constraints | bc_kv_rows.h | `#define BC_Q4_FP8_ATTN_BASE(` | #11 (file + DECLS phase) |
| b16-register-rows | bc_kv_rows.h | `#define BC_Q4_FP8_ATTN_ROWS(` | #11 (ROWS phase) |
| b16-kv-shared-chain | bc_kv_rows.h | `/* BC_KV_CHAIN_APPEND */` | #11 (CHAIN marker) |
| b16-plugin-declarations | r4d_plugin.h | `int     r4d_rad_attn_prefill_h256_gqa12_fp8(` | #10 |
| b16-page4-macro-cache-type | r4d_attn_paged_gqa8.hip | `g8_e4m3_cache()` def + `#define G8_BYTE_ENTRIES(TAG, ROWB, XOPT)` (generalised to `g8_byte_cache(a, LAYOUT)` + 4-arg macro) | #4 |
| b16-page4-macro-cache-checks | r4d_attn_paged_gqa8.hip | `!g8_e4m3_cache(a)` ×4 → `!g8_byte_cache(a, LAYOUT)` | #5 + #6 |
| b16-page4-instantiations | r4d_attn_paged_gqa8.hip | the whole post-rad0049 instantiation block (i8 line, fp8 `#if` block, i4r/i6r, `#undef G8_BYTE_ENTRIES`) → same block + `b16f8`/`b16i8` lines | #7 + #8 + #9 |
| b16-arch-q4-probe | qwen4exp_fp8.cpp | inserts `out->kv_layout_ok = …` before `out->kv_fp8_ok = native_e4m3_geometry(` | #3 |
| b16-q4-host-fixture | tests/arch_test.cpp | inserts rad0051's TEST before rad0049's TEST name | #13 |

Plus one **functional** dependency with no textual anchor: **#12 bc-kv-row-registry-hook**. rad0051 never touches r4d_rows.cpp; its rows (attn_prefill/decode_h256_gqa12_b16f8/b16i8, the gq/ghq variants, kv_store_b16f8/b16i8, qk_norm_rope_gate_kv_store_b16f8/b16i8) register only because #12 includes the BC_KV_ROWS phase into kKernels[], and their chain entries ride #12's `rad_kernel_chain` override.

So: **rad0051 needs rad0049 edits #3, #4, #5, #6, #7, #8, #9, #10, #11, #12, #13 — 11 of 13.** It does **not** need #1 (the `native_e4m3_geometry()` helper — only referenced inside #3's output line) or #2 (the declare() E4M3 rejection).

The 7 remaining rad0051 edits anchor to **upstream** text, not rad0049: r4d_model_bf16.hip ×3 (incl. the `/* The E4M3 store…` comment — the upstream fused E4M3 store), r4d_qk_norm_rope_gate.hip ×10, the gqa6 prefill/decode hip fences ×4, r4d_attn_paged_gqa8.hip ×7 (the Layout-parameter template/shim edits and the two `g8_*_launch<…, 0>` call sites — all in upstream macro body), r4d_shapes.cpp ×1, rad_gpu_shapes.h ×4, qwen4exp_fp8.cpp ×3 (validate/layout/reader-spelling), rad_block_attn_gated_q.h ×3, ref_attn.cpp ×5. And its own requires on **rad0050** supplies the runtime contract it compiles against: `RadKVLayout`, `RAD_KVQ_B16F8/B16I8`, `RAD_KV_LAYOUTS`, `rad_kvq_from_name`, `rad_kvq_desc`, `bc_kv_group_row_elems`, `ctx->kv_layout`, the `bf16_fp8`/`bf16_i8` `kv-cache-dtype` values (core/config.cpp, engine_bringup, rad_builder, kv.cpp, kvbind.cpp, kvstream/bringup.cpp).

**rad0052 also anchors into this stack** (it only `requires` rad0051, but textually):
- `b16-gqa6-page4` on rad0051's `#if G8_BLOCK_SIZE == 4 && R4D_ATTN_GQA == 12` / `G8_BYTE_ENTRIES(b16f8,` output (gqa8.hip);
- `b16-remaining-symbol-declarations` on rad0051's `int     r4d_rad_attn_prefill_h256_gqa12_b16f8(` (r4d_plugin.h);
- `b16-geometry-constraints`/`b16-geometry-rows` on rad0051's `#define BC_B16_QSA_BASE(` / `#define BC_B16_QSA_ROWS(` and `bc-kv-shared-chain-rad0052` on the same `/* BC_KV_CHAIN_APPEND */` marker (bc_kv_rows.h);
- `b16-q4-gqa6-admit`/`-error`/`-probe` on rad0051's validate block, error string and `kv_layout_ok` probe line (qwen4exp_fp8.cpp);
- **`b16-q4-tp4-fixture` directly on rad0049's TEST name** `qwen4exp_native_e4m3_uses_the_page4_attention_and_shared_mtp_group` (arch_test.cpp:367).

**Implications for the fp8 retirement (no action taken — inventory only):**

| item | verdict |
|---|---|
| rad0049 #11 bc_kv_rows.h — file + phase scaffolding (`#if defined(BC_KV_DECLS)…` + the three `/* BC_KV_*_APPEND */` markers) + #ifndef-guarded `BC_Q4_FP8_GEOMS` table position | KEEP — rad0051 (#3 of its edits) and rad0052 anchor here; the `#ifndef` guard is the designed extension point. The **content** of the Q4-FP8 DECLS block (`BC_Q4_FP8_ATTN_BASE`/`_C`), the ROWS block (`BC_Q4_FP8_ATTN_ROWS`) and the CHAIN expansion (`BC_Q4_FP8_CHAIN` + 8 `…_fp8kv` names) is the fp8-KV part: DELETE-able, but rad0051's `b16-register-constraints`/`b16-register-rows` anchors sit inside it → those two rad0051 edits must be re-anchored to the surviving `/* BC_KV_DECL_APPEND */` / `/* BC_KV_ROW_APPEND */` markers. `b16-kv-shared-chain` already anchors a surviving marker — unchanged. |
| rad0049 #12 bc-kv-row-registry-hook (r4d_rows.cpp) | KEEP as-is — it is the only registration point for all dependent KV rows (rad0051, rad0052). Its `kBcChained` list is built from the CHAIN phase, so it loses the 8 fp8kv names automatically when the CHAIN content is deleted. |
| rad0049 #4–#9 gqa8.hip edits | rad0051 consumes all of them. If the fp8 row/instantiation (#7's `G8_BYTE_ENTRIES(fp8, 512, 0)` block) goes, the rename + helper + 4 dtype checks (#4, #5, #6) and the i4r/i6r/undef renames (#8, #9) survive only as rad0051's anchor state → retiring them converts rad0051's three gqa8 edits (macro-cache-type, macro-cache-checks, page4-instantiations) from replacements into fresh insertions anchored on the upstream `G8_I8_ENTRIES` text, and the b16 rows would need `O_KVI8`-style XOPT handling reworked. Smaller delta: keep #4–#9 minus the fp8 line of #7; rad0051 needs no change then (its before-strings still match, just without the fp8 `#if` block — **note: b16-page4-instantiations' before-string contains the fp8 block, so it still needs one-line re-anchoring**). |
| rad0049 #10 r4d_plugin.h fp8 decls (12 lines) | DELETE — fp8 wrappers only; rad0051's `b16-plugin-declarations` re-anchors to the upstream `int     r4d_rad_attn_prefill_h256_gqa12_i8` line (the anchor rad0049 itself used). |
| rad0049 #1, #2, #3 (qwen4exp_fp8.cpp) | #1 helper + #2 declare-rejection: DELETE (fp8-KV admission only). #3 probe line `out->kv_fp8_ok = …`: DELETE as fp8 KV, but it is rad0051's `b16-arch-q4-probe` anchor → rad0051 re-anchors to the surrounding upstream probe text. `kv_fp8_ok` is an arch-probe ABI field (set here only; reader side is core/engine bringup — check rad0048/rad0050 surface before dropping the field itself). |
| rad0049 #13 arch_test.cpp E4M3 host test | DELETE with the rows it exercises; rad0051's `b16-q4-host-fixture` and rad0052's `b16-q4-tp4-fixture` both anchor its TEST name → both re-anchor (e.g. to rad0051's own `qwen4exp_packed_b16_…` TEST or the upstream `a_streamed_qwen4exp_…` test). |
| naming-exceptions.toml | 10 entries at `layer = "patch:rad0049_qwen4exp_e4m3_kv"`: KEEP `BC_KV_CHAIN`, `BC_KV_DECLS`, `BC_KV_ROWS`, `G8_BYTE_ENTRIES`, `rad_kernel_chain` (+ any further rad0049 entries below line 57) — all live in rad0051/52; DELETE `BC_Q4_FP8_ATTN_BASE`, `BC_Q4_FP8_ATTN_C`, `BC_Q4_FP8_ATTN_ROWS`, `BC_Q4_FP8_CHAIN`, `BC_Q4_FP8_GEOMS`. |
| patches/rad0053_v4_kv_layouts/, rad0054_attn_prefill_fp8/ | Part 1 archived their contents; the directories remain as empty `__pycache__` stubs — residue for cleanup. |
| rad0051/patch.py:224 comment | says "rad0053 patches these owned headers" — stale after the Part 1 renumber/archival (the owned headers `bc_b16_{prefill,decode}_impl.h` are patched by rad0052); cosmetic. |

Residue check: the only active-tree references to rad0049's symbols are rad0051, rad0052 and naming-exceptions.toml (archive rad0053/54 excluded per brief). No other patch touches `bc_kv_rows.h` or the `BC_KV_*` phases.

**Established during (b): `vendor/radiance` in this tree is the composed ABI44 source (pin + active patches), not bare upstream.** Its `libr4d/bc_kv_rows.h` carries rad0049's `BC_Q4_FP8_GEOMS` table (lines 6–7, fp8_e4m3 gqa12 + gqa6_bs4), the Q4-FP8 constraint/row/chain expansions (:207/:468/:474) and the `/* BC_KV_CHAIN_rad0051 */` (:480) / `/* BC_KV_CHAIN_rad0052 */` (:488) markers — composition order rad0049 → rad0051 → rad0052. Rows in bare-upstream `r4d_rows.cpp` vs patch-created rows:

| row name(s) | owner |
|---|---|
| `attn_{prefill,decode}_h256_gqa6_fp8kv`, `attn_prefill_h256_gqa6_fp8_{qk8,pv8,qk8pv8}`, `…_fp8v4_{qk8,pv8,qk8pv8}`, k6_v4 set (r4d_rows.cpp:3185–3222, gqa6 **page16**), `kv_store_fp8` (:3090), `kv_store_streamed_fp8` (:3111), `mla_attn_{rows,matrix,}_fp8kv` (:2966–2980), `dsa_{score,index_store,token_score}_fp8` (:2981–3031), libhalo `halo_attn_decode_h128_gqa4_fp8kv` (halo_rows.cpp:2766) | **bare upstream** — no shipped config uses fp8/fp8_v4/k6_v4 KV, so dead here, but vendor-owned: cannot delete, inventory note only |
| `attn_{prefill,decode,gq,ghq}_h256_gqa12_fp8kv` + `_h256_gqa6_bs4_` variants | **rad0049** (bc_kv_rows.h expansions; gqa12 page4 in bare upstream is bf16kv+i8 only, :3633–3708) |
| `attn_{prefill,decode,gq,ghq}_h256_gqa12_b16f8/b16i8`, `kv_store_b16f8/b16i8`, `qk_norm_rope_gate_kv_store_b16f8/b16i8` | **rad0051** |
| gqa6 b16 rows (page4 + page16), **`attn_decode_h128_gqa4_fp8kv` (DFlash drafter, bc_kv_rows.h:397, chain :487, launcher r4d_attn_paged_h128_gqa4.hip:37, decl r4d.h:111, called from r4d_attn_paged_h256_gqa6.hip:499)** | **rad0052** — the drafter row is an fp8-KV row with no shipped user (qwen27b drafter now bf16_i8/bf16): Part-2 DELETE candidate inside rad0052's content (`_DRAFTER_ROW` + the `b16-drafter-*` edits), sibling of our `attn_decode_h128_gqa4_fp8kv_bc` from section (a) |

## (c) tests and fixtures naming deleted rows

### Fixtures (`tools/tests/release/fixtures/`)

| file:line | what it is | shipped config? | verdict |
|---|---|---|---|
| libr3d_bc_row_answers.json:15 | `attn_decode_h128_gqa4_fp8kv_bc` entry (fp8_e4m3 drafter) | no | **DELETE** entry with the row (attn_decode_rows.cpp:58); test_libr3d_bc_reference_rows.py matches the built registration set against this fixture both ways (Part 1 removed 5 entries the same way) |
| libr3d_bc_row_answers.json:17 | `attn_decode_h256_gqa12_fp8kv_bc` entry | no | **DELETE** with attn_gqa12_rows.cpp:31 |
| libr3d_bc_row_answers.json:21 | `attn_prefill_h256_gqa12_fp8kv_bc` entry | no | **DELETE** with attn_gqa12_rows.cpp:25 |
| libr3d_bc_row_answers.json:67 | `kv_store_fp8_bc` entry | no | **DELETE** with kv_store_rows.cpp:29 (upstream's twin `kv_store_fp8` is vendor-native, r4d_rows.cpp:3090 — stays) |
| libr4d_attn_gqa12_rows.json:3,:72,:185 (+ `gated`/`lists` sections) | composed-tree reference fixture for the gqa12 fp8kv rows; wording matches rad0049's `_ATTN_ROWS` verbatim, so it describes **rad0049's rows** (extracted by macro-expanding `vendor/radiance`) | no | **DELETE** — vanishes on `--refresh` once rad0049's rows are gone; nothing upstream is described |
| libr4d_attn_decode_rows.json:147,:469 | `attn_decode_h128_gqa4_fp8kv` entry — **rad0052's** drafter row in the composed tree (not upstream: bare r4d_rows.cpp has only h128_gqa4 i8+bf16kv, :3278/:3284, chain :6222) | no | **DELETE** on `--refresh` after the rad0052 drafter-row removal above |
| libr4d_kv_store_rows.json:3–32 | `kv_store_fp8` entry — vendor-native upstream row (launch `r4d_rad_kv_store_fp8`) | no | **KEEP** — records the upstream inventory we cannot delete; the consuming test drops only our `_bc` coverage |
| shipped_graph_selections.json — fp8_e4m3 geometry bands: :112–186 + :834 (flashnext-tp2xtx); :1223–1295 + :1943 (flashnext-tp2xtx-r9700); :2384 (qwen27b-2xtx); :3005–3020 + :3234 (qwen27b-tp3-long-q8); :3900,:3909 (…-bf16); :4984 (qwen27b-tp3-q8); :5650,:5659 + :5877 (…-q8-capacity); :6543,:6552 (qwen4-tp2-xtx-iq4r) | per-config /graph captures of selected bands; the fp8 bands select `attn_{prefill,decode,gq}_h256_gqa12_fp8kv`, `attn_decode_h128_gqa4_fp8kv`, `kv_store_fp8` at `kv_dtype=fp8_e4m3`. Last touched by #3232, i.e. before the int8-KV switch (#3235/#3239); several sections already carry current bf16_i8 bands beside the stale fp8 ones (e.g. :2384 fp8 drafter next to :2393 `attn_decode_h256_gqa6_b16i8`) | no — current configs select i8/bf16_i8/bf16 KV | **RECAPTURE** per config with `tools/tests/release/shipped_graph_selections.py --config X --graph <fresh /graph export>`; the fp8 bands then drop by themselves. Consumers: test_libr3d_bc_reference_rows.py, test_libr3d_bc_op_schemas.py, test_libr3d_bc_own_rows.py, test_hc_rows_built.py, tools/lab/radiance/d3_coverage.py. If a recapture still shows fp8_e4m3 bands, that is a live consumer — flag to lead |

### Tests

| file:line | what it is | verdict |
|---|---|---|
| test_attn_gqa12_in_libr3d_bc.py:26–27, :73–74 | pins our `attn_gqa12_rows.cpp` (`k_prefill_fp8kv`/`k_decode_fp8kv`, ROWS = the two gqa12 fp8kv rows) against libr4d_attn_gqa12_rows.json | **DELETE** whole test — exists solely for the two rows retiring |
| test_attn_decode_rows_in_libr3d_bc.py:26 | ROWS list mixes `'attn_decode_h128_gqa4_fp8kv'` with surviving b16i8/bf16kv rows | **UPDATE** — drop the one fp8kv entry, keep the rest |
| test_kv_store_rows_in_libr3d_bc.py:26, :55, :61, :63–64 | ROWS = `["kv_store_fp8", "kv_store_page16_b16i8", "qk_…_page16_b16i8"]` + `k_kv_store_fp8` source assertions | **UPDATE** — drop `kv_store_fp8` and its assertions; keep b16i8 coverage |
| test_libr3d_bc_reference_rows.py:32,:36,:38 | reference set names all four `_bc` delete candidates | **UPDATE** — remove the four names (fixture entries above) |
| test_libr4d_rows_chain_names.py:9–10 | parser unit test; `attn_decode_h256_gqa12_fp8kv` is an example string literal only | **KEEP** (no semantic dependency; cosmetic) |
| libr4d_rows.py:340 | docstring example of the same chain-name parser | **KEEP** (comment) |
| tools/tests/patch/test_radiance_rad0049.py (e.g. :84 `r4d_rad_attn_{stage}_h256_gqa{gqa}_fp8` symbol checks) | exact-source replay + host-registry checks of rad0049's E4M3 KV package | **REDUCE** with rad0049's shrinkage: surviving assertions = the registry hook + bc_kv_rows.h scaffold; the row/launcher/declaration fixtures go. (Also replayed as PREFIX context by the rad0050/51/52 patch tests.) |
| tools/tests/patch/test_radiance_rad0051.py | mechanics replay of rad0051 on the composed ABI44 source | **KEEP** — the (b) re-anchoring is re-derived automatically by the replay |
| tools/tests/patch/test_radiance_kv_row_helper.py | "the owned KV row registry has one upstream attachment, which fails closed" (PACKAGES starts rad0049) | **KEEP** — tests the surviving hook; package list shrinks with rad0049 |
| tools/tests/release/test_attn_fp8_f16.py | the E4M3→f16 conversion shim (`shim/bc_attn_fp8_f16.h`) for gfx11 attention — dtype conversion used by the fp8-attention (checkpoint) paths; lists rad0051's owned headers as allowed callers | **KEEP** — not fp8 KV (see (a): flashnext's fp8 is the weight format) |
| tools/tests/release/test_attn_prefill_in_libr3d_bc.py | CMake guard that the composed rad0051 headers carry the native implementation | **KEEP** |
| tools/tests/patch/test_radiance_rad0052.py:62, :119 | gqa6 B16 geometry loops (`h256_gqa6_bs4` b16f8/b16i8) | **KEEP** for the b16 rows; loses the drafter-fp8kv assertions when the rad0052 drafter row goes |

### Config keys, contracts and other remnants

| file:line | what it is | shipped config? | verdict |
|---|---|---|---|
| components/serving/contract/serving.toml:1637 | `kv_cache_dtype` enum `values = ["bf16", "fp8", "bf16_i8", "i8"]` — the `"fp8"` value (native E4M3 KV, `cpp_type = "KvCacheDtype"`) | no — configs use i8/bf16_i8/bf16 only | **DELETE** `"fp8"` from values — its only consumers are the retiring fp8-KV rows. (rad0050's engine parser accepts a wider set, `bf16, i8, i6r, i4r, fp8, bf16_fp8, bf16_i8` — the serving enum is a subset; trimming it changes only the spec surface) |
| rad0050 patch → core/config.cpp layout table (`{"fp8", RAD_KVQ_NONE, RAD_F8E4M3, 512, 4096}`, plus the `"fp8"` parse mappings and the `--kv-cache-dtype` error string) | engine-side `fp8` dtype → 512-byte row = rad0049's page4 E4M3 geometry | no | **FLAG** — same retirement, but inside rad0050 (required by rad0051/52, stays active): surgical removal of the `fp8` value row/mappings, not a package retirement |
| rad0050 `{"bf16_fp8", RAD_KVQ_B16F8, …}` + rad0051/52 `*_b16f8` rows (`BF16 K, E4M3 V`) | mixed layout with an fp8 KV component | no — `bf16_fp8` appears in no config; the only test reference is tools/tests/patch/test_radiance_rad0052.py | **UNSURE — lead decision.** If "fp8 KV" covers mixed layouts, the b16f8 rows/value retire too — but they live inside the kept rad0051/52 packages, so it is a surgical removal (rows, table entry, rad0052 geometry loop entries), not a patch retirement. If the decision is fp8_e4m3-KV-only, b16f8 stays dormant |
| reference/serving-settings-inventory.toml:153 | `engine.--kv-cache-dtype` setting record (no value list) | n/a | **KEEP** — value-agnostic |
| model_constant_guard.toml:213–216 | allow entry pinning rad0049's `patch.toml order = 49` | n/a | **CLEANUP** when rad0049 retires (or repackages) — orphaned allow anchor; the :219/:225 entries pin rad0050's fixture text and stay |
| naming-exceptions.toml:26–48 | `BC_Q4_FP8_ATTN_BASE/_C/_ROWS/_CHAIN/_GEOMS` entries (layer rad0049) vs `BC_KV_*`, `G8_BYTE_ENTRIES`, `rad_kernel_chain` entries | n/a | per (b): **DELETE** the five `BC_Q4_FP8_*`, **KEEP** the shared-infrastructure entries |
| components/libr3d-bc/README.md:24 | documents `attn_{prefill,decode}_h256_gqa12_fp8kv_bc` and the "runs upstream attention then `gate_quant_fp8`" story | n/a | **UPDATE** — reword when the rows go (`gate_quant_fp8_bc` itself stays: non-KV activation quantiser, section (a)) |
| components/libr3d-bc/CMakeLists.txt:104 | comment listing `kv_store_fp8` among libr4d's KV-store units built through the shim | n/a | **UPDATE** — drop the name; the unit build stays (it also carries the b16i8 launchers) |
| components/libr3d-bc/registry.cpp:123 | comment listing the `kv_store_fp8` row | n/a | **UPDATE** — drop the name |
| rad0052 patch.py:228 | chain-list insertion carries `"attn_decode_h128_gqa4_fp8kv"` | n/a | **UPDATE** — drop the entry when the rad0052 drafter row is removed (a dangling chain name is inert — the classifier matches rows by name — but it is dead inventory) |
| rad0051 patch.py:224 | comment "rad0053 patches these owned headers" — stale since Part 1's archival (it is rad0052) | n/a | **KEEP/optional** — cosmetic |
| patches/rad0053_v4_kv_layouts/, patches/rad0054_attn_prefill_fp8/ | empty `__pycache__` stubs left by Part 1's archival | n/a | **CLEANUP** — remove the empty directories |
| docs/planning/*, docs/evidence/*, docs/design/radiance-libr3-row-disposition.md, docs/research/*, releases/v2.5.0–v2.9.0-patches.md, .audiagentic/runtime records | historical mentions of fp8kv rows | n/a | **KEEP** — evidence and planning history is immutable; no action |

## Summary — what Part 2 deletes and what it must re-anchor

**Rows out (fp8 KV, no shipped user):**
1. libr3d-bc: `attn_prefill_h256_gqa12_fp8kv_bc` (attn_gqa12_rows.cpp:25), `attn_decode_h256_gqa12_fp8kv_bc` (:31), `attn_decode_h128_gqa4_fp8kv_bc` (attn_decode_rows.cpp:58), `kv_store_fp8_bc` (kv_store_rows.cpp:29 + launcher r4d_rad_kv_store_fp8 :34) — section (a).
2. rad0049: the `BC_Q4_FP8_*` content of `bc_kv_rows.h` (8 rows: gqa12 + gqa6_bs4 × prefill/decode/gq/ghq), the 12 fp8 wrapper declarations in r4d_plugin.h, the gqa8.hip fp8 instantiation (plus, if the rename is reverted, the `g8_e4m3_cache`/dtype-check cluster), the qwen4exp E4M3 geometry/declare/probe, the E4M3 host test — (b).
3. rad0052: the `attn_decode_h128_gqa4_fp8kv` drafter row + its launcher/declaration/chain entry — (c).
4. serving.toml: the `"fp8"` `kv_cache_dtype` value; rad0050: the `fp8` layout-table row/parse mappings (surgical) — (c).

**Re-anchoring owed by the deletion (rad0049 → rad0051 → rad0052):**
- rad0051: 9 edits re-anchor (bc_kv_rows.h ×2 → the `/* BC_KV_DECL_APPEND */`/`/* BC_KV_ROW_APPEND */` markers; r4d_plugin.h ×1 → the upstream `…_h256_gqa12_i8` decl; gqa8.hip ×3 → upstream `G8_I8_ENTRIES` text, becoming insertions of the dtype checks; qwen4exp probe ×1 → surrounding upstream probe text; arch_test fixture ×1 → rad0051's own TEST or the upstream streamed-qwen4exp TEST).
- rad0052: 1 edit re-anchors (`b16-q4-tp4-fixture` → same new TEST anchor); the drafter-row removal drops its chain entry.
- Survives untouched: rad0049's registry hook (#12) + bc_kv_rows.h phase scaffolding, all of rad0050, rad0051's b16i8 content, rad0052's b16 geometry content.

**Not fp8 KV (explicitly kept):** the four activation-quantiser rows from (a) (`had_quant_act_fp8_bc`, `gated_had_quant_fp8_bc`, `gate_quant_fp8_bc`, `gated_quant_fp8_bc`), the E4M3→f16 conversion shim and its test (test_attn_fp8_f16.py), `hc_rows`/collectives e4m3 operands, and all bare-upstream fp8 rows (gqa6 page16 fp8kv/fp8v4/k6v4/qk8/pv8 set, `kv_store_fp8`, MLA `*_fp8kv`, `dsa_*_fp8`, libhalo drafter) — vendor-owned, dead in our configs, inventory note only.

