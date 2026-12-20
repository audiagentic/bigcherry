# Duplicate-kernel report: our XTX libraries vs upstream libr3d v2.10.1

**Question (lead brief, 2026-12-20):** which kernel rows that OUR XTX libraries register does upstream's XTX
library (libr3d at v2.10.1) already provide for the **same operation, type combination and shape**?

**Keep rule (owner):** keep our kernel only if it adds a cache type upstream lacks (bf16_i8 = 16-bit keys,
int8 values) or it has a **measured speed-up** (look in `docs/evidence/`). Everything else is a delete
candidate. Ignore libr4d.

**Sources**

| Side | What | Where |
|---|---|---|
| Ours | every row registered by `engines/radiance/components/libr3d-bc` and `libr2d-bc` in worktree `bump-port-ts3` (HEAD 2026-12-20, pin still v2.9.0, rad0081/rad0017/rad0018 already ported) | 108 registrations, 104 unique names (4 names registered in both components) |
| Upstream | `libr3d` at tag **v2.10.1** from the upstream mirror (220 rows; `R3D_DENSE_IQR` is ON by default, so the dense iqr/i8 rows in `r3d_i8_gemm_rows.h` are included) | `up-r3d-2.10.1/libr3d/` (extracted via `git archive v2.10.1 libr3d`), inventory in `inv-up.txt` |
| Evidence | measured own-vs-stock A/B (rad-kbench, gfx1100, 7900 XTX) and the band-coverage matrix | `docs/evidence/2026-12-13-rum32-d3-2-own-vs-stock/` (rows.csv), `docs/evidence/2026-12-13-rum32-d3-0-recount/` (matrix.json), `docs/evidence/2026-12-06-rum26-w4-row/` |

**Validity caveats (read before the verdicts)**

1. The D3-0/D3-2 evidence ran at the **2090.7.1 pin (v2.9.x)**, not v2.10.1, and on main@2026-12-13. This
   worktree is newer (main merged 12-20): **12 of D3-2's 15 "delete" rows are already removed from main**
   (`docs/evidence/2026-12-13-rum32-d3-2-delete13/`; 13 deleted, `hc_write_read_e4m3_bc` restored by #2813
   because Qwen4's hc weights need one stored form), the gqa6-fp8-KV attn rows were retired with the int8-KV
   switch (#3235/#3239, rum55-fp8-retire), and `attn_decode_gq_h256_gqa12_fp8kv_bc` retired with #3236. This
   report lists only the rows this worktree actually registers.
2. Three D3-2 "delete" rows are **still registered** here: `hc_write_read_e4m3_bc`, `logits_gemm_i8_bc`,
   `moe_gather_bf16_bc` (D3-2: "stay for later slices"). They are the clearest delete candidates.
3. D3-2 "keep" verdicts that rest on *stock having no case for a geometry* (unpaired cases) are partly an
   artifact of the **v2.9.x engine's tierexec row selection** (the code Task A's rad0081 ports); v2.10.1
   registers the same i8 rows, so those keeps need re-measurement at the new pin. Flagged row by row.
4. `libr2d-bc` rows target **RDNA2/gfx1030** (6900 XT), not XTX. They are listed because the brief names the
   component, but upstream libr3d (an XTX library) is never loaded on gfx1030 — for those, "duplicate" in the
   practical sense does not apply; the verdict says what upstream libr3d provides for the same op/type/shape.
5. The engine's own band-coverage verdicts (D3-0) match across the `device.p2p` fact for the collective rows;
   the deployment evidence says the shipped XTX host has **no peer-to-peer link**, so the `_host` (p2p=0)
   rows are the ones every served multi-card layout selects — see the collectives section.

**Verdict key**

- **KEEP-new-type** — our row provides a type/form upstream v2.10.1 has no row for (bf16_i8 cache, the p2p=0
  host-mailbox wire, a general-n quant form, an op upstream doesn't register). Upstream column: the nearest
  row, or `none`.
- **KEEP-measured** — `docs/evidence/` shows our row faster than the stock alternative at some geometry; the
  evidence file and the numbers are cited.
- **DUPLICATE** — upstream v2.10.1 provides the same op/type/shape (exact twin or a covering row) and we have
  neither a new type nor a measured speed-up. Delete candidate.
- **UNSURE** — said why; do not delete without the named follow-up.

Line numbers on the upstream side are `r3d_rows.cpp:LINE` or `r3d_i8_gemm_rows.h:LINE` at v2.10.1.

---

## Table

### libr3d-bc — collectives (host-mailbox wire, `device.p2p = 0`)

Upstream registers the same-name P2P rows, all of which carry `C_P2P` (`device.p2p = 1`): on the shipped XTX
host there is **no peer-to-peer link** (`docs/evidence/2026-12-08-rcs29-collectives/`: "these are the
collective rows every served multi-card layout selects"), so upstream's rows do not apply there at all. D3-0's
static "redundant" class for these rows matches bands across the p2p fact and should not be read as
"stock covers them" in the deployment world.

| our row | file:line | upstream row (v2.10.1) | verdict |
|---|---|---|---|
| ar_gather_2rank_host | libr3d-bc/collectives_rows.cpp:69 | ar_gather_2rank (r3d_rows.cpp:3217, p2p=1) | KEEP-new-type — p2p=0 host-mailbox wire; upstream twin requires peer access |
| ar_gather_3rank_host | libr3d-bc/collectives_rows.cpp:111 | ar_gather_3rank (r3d_rows.cpp:3259, p2p=1) | KEEP-new-type — same |
| ar_oneshot_2rank_exact_host | libr3d-bc/collectives_rows.cpp:75 | ar_oneshot_2rank_exact (r3d_rows.cpp:3235, p2p=1) | KEEP-new-type — same |
| ar_oneshot_2rank_wht6_host | libr3d-bc/collectives_rows.cpp:81 | ar_oneshot_2rank_wht6 (r3d_rows.cpp:3241, p2p=1) | KEEP-new-type — same |
| ar_oneshot_2rank_wht6_lane_host | libr3d-bc/collectives_rows.cpp:87 | ar_oneshot_2rank_wht6_lane (r3d_rows.cpp:3253, p2p=1) | KEEP-new-type — same |
| ar_oneshot_3rank_exact_host | libr3d-bc/collectives_rows.cpp:117 | ar_oneshot_3rank_exact (r3d_rows.cpp:3265, p2p=1) | KEEP-new-type — same |
| ar_twoshot_3rank_exact_host | libr3d-bc/collectives_rows.cpp:123 | ar_twoshot_3rank_exact (r3d_rows.cpp:3184, p2p=1) | KEEP-new-type — same |
| ar_twoshot_8rank_exact_host | libr3d-bc/collectives_rows.cpp:129 | ar_twoshot_8rank_exact (r3d_rows.cpp:3209, p2p=1) | KEEP-new-type — same wire form; caveat: no shipped 8-rank band (D3-0: unreached) |
| ar_gather_hc_write_host | libr3d-bc/collectives_rows.cpp:105 | ar_gather_hc_write (r3d_rows.cpp:3416, p2p=1) | KEEP-new-type — same |
| ar_hc_write_host | libr3d-bc/collectives_rows.cpp:99 | ar_hc_write (r3d_rows.cpp:3404, p2p=1) | KEEP-new-type — same |
| ar_rmsnorm_had_quant_iq8r_host | libr3d-bc/collectives_rows.cpp:93 | ar_rmsnorm_had_quant_iq8r (r3d_rows.cpp:3339, p2p=1) | KEEP-new-type — same |

### libr3d-bc — attention (attn_paged / gated)

| our row | file:line | upstream row (v2.10.1) | verdict |
|---|---|---|---|
| attn_decode_h128_gqa4_bf16kv_bc | libr3d-bc/attn_decode_rows.cpp:70 | attn_decode_h128_gqa4_bf16kv (r3d_rows.cpp:2892) — exact constraint twin | DUPLICATE — twin added upstream (absent at v2.9.x, which is why D3-2's stock had no case: 6/6 unpaired); no measured speed-up for ours |
| attn_decode_h128_gqa4_fp8kv_bc | libr3d-bc/attn_decode_rows.cpp:58 | attn_paged_fp8_decode (r3d_rows.cpp:2580) — generic h128 fp8 decode row covers gqa4/bs16/window | DUPLICATE — upstream covers the band; never measured in D3-2; note fp8 KV is being retired from XTX serving (#3235/#3239) |
| attn_decode_h128_gqa8w_i8_bc | libr3d-bc/attn_decode_rows.cpp:76 | attn_decode_h128_gqa8w_i8 (r3d_rows.cpp:2904) — exact twin | DUPLICATE — D3-0 called it "needed" at v2.9.x (no twin then); v2.10.1 registers the twin |
| attn_decode_h256_gqa12_fp8kv_bc | libr3d-bc/attn_gqa12_rows.cpp:31 | none (no h256 fp8-kv row upstream; fp8 decode rows are h128-only) | KEEP-new-type — band only our library covers (D3-0: needed 2/2) |
| attn_decode_h256_gqa6_b16i8_bc | libr3d-bc/attn_decode_rows.cpp:52 | none (no bf16_i8 row anywhere upstream) | KEEP-new-type — **bf16_i8** (16-bit keys, int8 values); D3-0: needed 32/32 |
| attn_decode_h256_gqa6_bf16kv_bc | libr3d-bc/attn_decode_rows.cpp:64 | attn_decode_h256_gqa6_bf16kv (r3d_rows.cpp:2871) — exact twin | DUPLICATE — twin added upstream (8/8 unpaired at v2.9.x); no measured speed-up |
| attn_decode_h256_gqa8_bs4_i8_bc | libr3d-bc/attn_gqa8_bs4_rows.cpp:46 | attn_decode_h256_gqa8_bs4_i8 (r3d_rows.cpp:2983) — exact twin | DUPLICATE — D3-0: redundant (stock covers all bands) |
| attn_prefill_h256_gqa12_fp8kv_bc | libr3d-bc/attn_gqa12_rows.cpp:25 | none | KEEP-new-type — D3-0: needed 16/16 |
| attn_prefill_h256_gqa6_b16i8_bc | libr3d-bc/attn_decode_rows.cpp:46 | none | KEEP-new-type — **bf16_i8**; D3-0: needed 64/64 |
| attn_prefill_h256_gqa6_bf16kv_bc | libr3d-bc/attn_prefill_rows.cpp:24 | attn_prefill_h256_gqa6_bf16kv (r3d_rows.cpp:2865) — exact twin | DUPLICATE — D3-2: stock faster at every paired case (median 0.52); the v2.9.x "keep" rested on 4/8 unpaired geometries the v2.10.1 twin covers |
| attn_prefill_h256_gqa8_bs4_i8_bc | libr3d-bc/attn_gqa8_bs4_rows.cpp:40 | attn_prefill_h256_gqa8_bs4_i8 (r3d_rows.cpp:2989) — exact twin | DUPLICATE — D3-0: redundant |
| attn_decode_ghq_h256_gqa8_bs4_i8_bc | libr3d-bc/attn_gqa8_bs4_rows.cpp:52 | attn_decode_ghq_h256_gqa8_bs4_i8 (r3d_rows.cpp:3007) — exact twin | DUPLICATE — D3-0: redundant |

### libr3d-bc — fused/gate/had quant

| our row | file:line | upstream row (v2.10.1) | verdict |
|---|---|---|---|
| gate_had_quant_i8g_bc | libr3d-bc/fused_quant_rows.cpp:46 | gate_had_quant_i8g_bf16 (r3d_rows.cpp:2124) — exact twin | DUPLICATE — D3-0: redundant; not measured in D3-2 |
| gate_had_quant_iq8r_bc | libr3d-bc/fused_quant_rows.cpp:52 | gate_had_quant_iq8r (r3d_rows.cpp:2130) — exact twin | DUPLICATE |
| gate_quant_fp8_bc | libr3d-bc/fused_quant_rows.cpp:58 | none (op `gate_quant_fp8` not registered upstream; nearest is the different `gated_quant_fp8`) | KEEP-new-type — D3-0: needed 2/2 |
| gated_had_quant_fp8_bc | libr3d-bc/moe_helper_rows.cpp:26 | gated_had_quant_fp8_bf16 (r3d_rows.cpp:2074) — **single-group n=128 form only**; ours takes any n%128 | UNSURE — upstream covers only n=128; ours also n>128 (helper-only row, D3-0: no shipped band); no timing. Delete only if the helper never runs n>128 |
| gated_had_quant_i8g_bc | libr3d-bc/fused_quant_rows.cpp:64 | gated_had_quant_i8g_bf16 (r3d_rows.cpp:2104, n=128) + gated_had_quant_i8g_g128_bf16 (r3d_rows.cpp:2110, n>=256) — together cover n%128 | DUPLICATE — D3-0: redundant |
| gated_had_quant_iq8r_bc | libr3d-bc/fused_quant_rows.cpp:70 | gated_had_quant_iq8r (r3d_rows.cpp:2116) — exact twin | DUPLICATE |
| gated_quant_fp8_bc | libr3d-bc/fused_quant_rows.cpp:76 | gated_quant_fp8_bf16 (r3d_rows.cpp:2148) — exact twin | **KEEP-measured** — D3-2: stock/own min 1.05, median 1.06 (we are faster at every paired case) [rows.csv, 2026-12-13-rum32-d3-2-own-vs-stock] |
| had_quant_act_fp8_bc | libr3d-bc/wfmt_rows.cpp:17 | had_quant_act_fp8_bf16 (r3d_rows.cpp:2068) — **n=128 only**; ours takes n%128 | KEEP-new-type — general-n form upstream lacks; D3-0: needed 2/2 |
| had_quant_act_i8g_bc | libr3d-bc/quant_vit_rows.cpp:28 | had_quant_act_i8g_bf16 (r3d_rows.cpp:2086) — exact twin (+halo :2092) | **KEEP-measured** — D3-2: max 2.06 (we are 2x faster at a geometry), median 0.69 [rows.csv] |
| quant_act_i8g_bc | libr3d-bc/quant_vit_rows.cpp:22 | quant_act_i8g_bf16 (r3d_rows.cpp:2042) — exact twin | **KEEP-measured** — D3-2: min 1.15, median 1.16, max 1.47 (we are 15–47% faster) [rows.csv] |
| rmsnorm_had_quant_iq8r_bc | libr3d-bc/fused_quant_rows.cpp:82 | rmsnorm_had_quant_iq8r (r3d_rows.cpp:2142) — twin, but requires n>=512; ours also n=256 | DUPLICATE — D3-0: redundant (stock covers all 6 shipped bands; the n=256 form is not one of them); no timing |

### libr3d-bc — GDN / dense GEMMs

| our row | file:line | upstream row (v2.10.1) | verdict |
|---|---|---|---|
| gdn_conv_recurrent_update_k128_v128_bf16_bc | libr3d-bc/dense_gdn_rows.cpp:86 | gdn_conv_recurrent_update_k128_v128 (r3d_rows.cpp:2462) — covers (no q_len cap) | DUPLICATE — D3-0: redundant; not measured |
| gdn_conv_recurrent_update_had_k128_v128_bf16_bc | libr3d-bc/dense_gdn_rows.cpp:92 | gdn_conv_recurrent_update_had_k128_v128_bf16 (r3d_rows.cpp:2468) — covers | DUPLICATE — D3-0: redundant; not measured |
| gdn_recurrent_update_k128_v128_bf16_fp32state_bc | libr3d-bc/dense_gdn_rows.cpp:80 | gdn_recurrent_update_k128_v128 (r3d_rows.cpp:2456) — twin | **KEEP-measured** — D3-2: min 1.05, median 1.13, max 1.28 (we are faster) [rows.csv] |
| gemm_bf16_nt_m16_bc | libr3d-bc/dense_gdn_rows.cpp:98 | gemm_nt_bf16_m16_halo (r3d_rows.cpp:3165) — exact twin | **KEEP-measured** — D3-2: max 1.29 (we are faster at wide-K geometries), median 0.65 (stock faster elsewhere) [rows.csv] — keep is the wide-K band only |
| gemm_w2a8_nt_bc | libr3d-bc/dense_gdn_rows.cpp:104 | gemm_nt_q_w2a8_m16 (r3d_rows.cpp:3074, M<=16) + gemm_nt_q_w2a8_tiled (r3d_rows.cpp:3080, M>=17) — together cover any M | DUPLICATE — D3-0: redundant; not measured |
| prefetch_bc | libr3d-bc/dense_gdn_rows.cpp:110 | prefetch (r3d_rows.cpp:2062) — exact twin | DUPLICATE — D3-0: redundant; not measured |

### libr3d-bc — i8/iq8r GEMM family (`gemm_nt_q`, `gemm_nt_q_multi`)

Upstream v2.10.1 registers the dense-iqr set in `r3d_i8_gemm_rows.h` (the `R3D_DENSE_IQR` default-ON option):
`gemm_nt_q_i8a8` (:19), `_iq8r_halo_m16` (:55), `_iq8r_halo_tiled` (:71), `_i8a8_halo_m16` (:93),
`_i8a8_halo_tiled` (:108), `_iqr`/`_iqr_m64`/`_iqr_tiled` (:126/:146/:162). The same file exists at v2.9.0,
so D3-2's unpaired cases below are the **v2.9.x engine's tierexec selection** (the code Task A's rad0081
ports), not a missing row — re-measure at the v2.10.1 pin before deleting any row kept only for unpaired bands.

| our row | file:line | upstream row (v2.10.1) | verdict |
|---|---|---|---|
| gemm_i8a8_nt_m16_bc | libr3d-bc/i8a8_rows.cpp:48 | gemm_nt_q_i8a8_halo_m16 (r3d_i8_gemm_rows.h:93) — exact twin (+scalar _i8a8 :19) | **KEEP-measured** — D3-2: max 4.79 (we are ~4.8x faster at a geometry), median 1.10; 16/144 unpaired [rows.csv] |
| gemm_i8a8_tiled_bc | libr3d-bc/i8a8_rows.cpp:52 | gemm_nt_q_i8a8_halo_tiled (r3d_i8_gemm_rows.h:108) — exact twin | UNSURE (leans DUPLICATE) — D3-2's keep rests entirely on 30/60 unpaired geometries (stock faster at every paired case, median 0.59); those bands are tierexec-selection at the old pin — re-measure at v2.10.1 |
| gemm_i8a8_row_bc | libr3d-bc/i8a8_rows.cpp:55 | gemm_nt_q_i8a8 (r3d_i8_gemm_rows.h:19) — any-M i8a8 row, weight in stored (row-major) order | UNSURE — upstream's scalar i8a8 row appears to cover the w_rb=1 (row-major weight) form, but its constraints do not state the weight form explicitly and the row was never A/B'd; D3-0: redundant at v2.9.x |
| gemm_iq8r_nt_m16_bc | libr3d-bc/i8a8_rows.cpp:58 | gemm_nt_q_iq8r_halo_m16 (r3d_i8_gemm_rows.h:55) — exact twin | **KEEP-measured** — D3-2: max 2.67 (we are faster at a geometry), median 1.01 [rows.csv] |
| gemm_iq8r_tiled_bc | libr3d-bc/i8a8_rows.cpp:62 | gemm_nt_q_iq8r_halo_tiled (r3d_i8_gemm_rows.h:71) — exact twin | DUPLICATE — never measured in D3-2; upstream twin present at both pins |
| gemm_nt_q_iq8r_halo_tiled_bc | libr3d-bc/registry.cpp:37 | gemm_nt_q_iq8r_halo_tiled (r3d_i8_gemm_rows.h:71) — upstream's row is any-M; ours is a clone with the M>=65 floor | **KEEP-measured** (marginal) — D3-2: min 1.00, median 1.01, max 1.05 (never slower, up to 5% faster); 12/24 unpaired [rows.csv] |
| gemm_i8a8_multi_m16_bc | libr3d-bc/i8a8_rows.cpp:66 | none (op `gemm_nt_q_multi` not registered upstream) | KEEP-new-type — fused q/k/v multi-GEMM (added #3144); op absent upstream; not in the D3-0 matrix (newer than it) |
| gemm_iq8r_multi_m16_bc | libr3d-bc/i8a8_rows.cpp:71 | none | KEEP-new-type — same |

### libr3d-bc — hc (head-cache) rows

| our row | file:line | upstream row (v2.10.1) | verdict |
|---|---|---|---|
| hc_read_bf16_bc | libr3d-bc/hc_rows.cpp:35 | hc_read_bf16 (r3d_rows.cpp:3381) — exact twin | DUPLICATE — D3-0: redundant; not measured |
| hc_read_e4m3_bc | libr3d-bc/registry.cpp:71 | hc_read_e4m3 (r3d_rows.cpp:3387) — superset (n%512 vs our n=2048) | **KEEP-measured** — D3-2: max 1.54 (we are 54% faster at a geometry), median 0.88 [rows.csv] |
| hc_read_e4m3_general_bc | libr3d-bc/hc_rows.cpp:41 | hc_read_e4m3 (r3d_rows.cpp:3387) — exact twin | **KEEP-measured** — D3-2: min 0.20 / max 1.21 — we are faster at some geometries, stock at others [rows.csv] |
| hc_write_read_e4m3_bc | libr3d-bc/hc_rows.cpp:47 | hc_write_read_e4m3 (r3d_rows.cpp:3399) — exact twin | **DUPLICATE (measured)** — D3-2: stock 2–5x faster (min 0.21, median 0.32, max 0.59); deleted by delete13, restored by #2813 for stored-form reasons, and an unmerged 12-16 commit (7fb3db90d) moves it back to stock |

### libr3d-bc — kv_store / logits

| our row | file:line | upstream row (v2.10.1) | verdict |
|---|---|---|---|
| kv_store_fp8_bc | libr3d-bc/kv_store_rows.cpp:29 | none (upstream kv_store rows are i4r/i6r only: r3d_rows.cpp:2723/2729) | KEEP-new-type — fp8-e4m3 store form upstream lacks; D3-0: needed 24/24; caveat: fp8 KV is being retired from XTX serving (#3235/#3239) |
| kv_store_page16_b16i8_bc | libr3d-bc/kv_store_rows.cpp:35 | none | KEEP-new-type — **bf16_i8**; D3-0: needed 8/8 |
| qk_norm_rope_gate_kv_store_page16_b16i8_bc | libr3d-bc/kv_store_rows.cpp:39 | none (upstream: i4r/i6r only, r3d_rows.cpp:2699/2705) | KEEP-new-type — **bf16_i8**; D3-0: needed 8/8 |
| logits_gemm_i8_bc | libr3d-bc/registry.cpp:77 | logits_gemm_i8 (r3d_rows.cpp:3126) — exact twin | **DUPLICATE (measured)** — D3-2: stock up to 2.4x faster (min 0.41, median 0.95, max 0.98); D3-2: "stays for later slices" |

### libr3d-bc — MoE

| our row | file:line | upstream row (v2.10.1) | verdict |
|---|---|---|---|
| moe_gather_bf16_bc | libr3d-bc/moe_bf16_rows.cpp:41 | moe_gather_halo (r3d_rows.cpp:2332) — exact twin | **DUPLICATE (measured)** — D3-2: stock equal-or-faster at every case (min 0.72, median 1.00, max 1.03); D3-2: "stays for later slices" |
| moe_gemm_bf16_bc | libr3d-bc/moe_bf16_rows.cpp:35 | moe_gemm_bf16 (r3d_rows.cpp:2362) — covers (no N/K constraints) | UNSURE — D3-2 "keep" rests on 40/40 unpaired (the v2.9.x stock never ran a case for this row); v2.10.1's row is looser and may cover all bands — re-measure at the new pin |
| moe_gemm_i8a8_bc | libr3d-bc/moe_w4i8_rows.cpp:36 | moe_gemm_i8a8 (r3d_rows.cpp:2393) — **identical constraints** | UNSURE — D3-2 "keep" rests on 20/20 unpaired (v2.9.x selection); the v2.10.1 twin is exact — re-measure before deleting |
| moe_gemm_iqr_bc | libr3d-bc/moe_iqr_rows.cpp:21 | moe_gemm_iqr (r3d_rows.cpp:2349) — twin (N%16, K%128, group 128, i8a8h, <=512 experts) | DUPLICATE — D3-0: redundant; not measured |
| moe_gemm_w4a8_bc | libr3d-bc/moe_helper_rows.cpp:20 | moe_gemm_w4a8 (r3d_rows.cpp:2382) covers **only the base `w4a8` dtype**; upstream's w4nl row (:2407) requires i8 activation, not e4m3 | KEEP-new-type — 6 of the 7 registered dtypes (w4a8h, w4nla8h, w4nl64a8h, w4nl32a8h, w5nl64a8h, w6nl64a8h) have no upstream row; D3-0: helper-only |
| moe_gemm_w4a8i8_bc | libr3d-bc/moe_w4i8_rows.cpp:43 | moe_gemm_w4nl (r3d_rows.cpp:2407) — covers only `w4nl64a8i8h`/`w4nl32a8i8h`; `w4a8i8`/`w4a8i8h` have no upstream row | **KEEP-measured** — D3-2: max 1.30 (we are faster at a geometry), median 0.97 [rows.csv]; also adds the w4a8i8/w4a8i8h dtypes upstream lacks |
| router_gemm_topk_scatter_bf16_bc | libr3d-bc/moe_bf16_rows.cpp:29 | moe_router_gemm_topk_scatter_upto64 (r3d_rows.cpp:2304) — exact twin (M 1..64, K%16, <=512 experts, top_k<=32) | UNSURE — D3-2 kept it on coverage only (6 unpaired geometries, **no timing pairs at all**); the v2.10.1 twin is exact — re-measure before deleting |

### libr3d-bc — runtime-named W4 GEMV row

| our row | file:line | upstream row (v2.10.1) | verdict |
|---|---|---|---|
| moe_gemm_w4a8_gemv_bc | libr3d-bc/w4_gemv_row.hip:39 | moe_gemm_w4a8 (r3d_rows.cpp:2382) — its decode band is M*top_k<=16; the GEMV form itself has no dedicated upstream row | **KEEP-measured** — the row's band is a measured one: `engines/radiance/components/moe-remote/w4_gemv_bands.h` (generated from the named runs; gfx1100 GU/DN M 1..32) records where the owned GEMV form was measured faster than the arm production would otherwise run |

### libr3d-bc — DeepSeek-V4.1 rows (libr4d `.inc` text, `_bc` appended at runtime)

All 39 rows come from `r4d_ds41_{elem,sparse,ggml}.inc` (v2.9.0 text) included by
`libr3d-bc/ds41_rows.cpp`. **Upstream libr3d v2.10.1 registers none of these ops** (verified: zero rows for
token_map, stream_gate_add, ds41_rope_rows, quant_roundtrip, mhc_*, softmax_pool, entry_store,
router_scored_topk*, ds41_vit_rope2d, ds41_pack3x3, ds41_span_rows, embed_lookup_planes,
rmsnorm_rope_roundtrip, rope_rows_roundtrip, attn_sparse_sink, index_score, index_candidates, index_topk,
gemm_nt_ggml, moe_gemm_ggml, logits_gemm_ggml, embed_lookup_ggml). D3-0 classifies all of them "unreached"
only because the recorded graph fixtures hold no DeepSeek config — "they are not dead" (D3-0 README).
libr4d itself is a gfx1201 library, so on gfx1100 only our rows provide these ops.

| our row | file:line | upstream row (v2.10.1) | verdict |
|---|---|---|---|
| token_map_i32_bc | libr3d-bc/ds41_rows.cpp <- r4d_ds41_elem.inc:118 (v2.9.0) | none | KEEP-new-type — op absent upstream |
| stream_gate_add_bf16_bc | r4d_ds41_elem.inc:122 | none | KEEP-new-type — op absent upstream |
| ds41_rope_rows_bf16_bc | r4d_ds41_elem.inc:129 | none | KEEP-new-type — op absent upstream |
| quant_roundtrip_fp8_bf16_bc | r4d_ds41_elem.inc:134 | none | KEEP-new-type — op absent upstream |
| quant_roundtrip_fp4_bf16_bc | r4d_ds41_elem.inc:140 | none | KEEP-new-type — op absent upstream |
| mhc_mix_bf16_bc | r4d_ds41_elem.inc:146 | none | KEEP-new-type — op absent upstream |
| mhc_collapse_bf16_bc | r4d_ds41_elem.inc:153 | none | KEEP-new-type — op absent upstream |
| softmax_pool_bf16_bc | r4d_ds41_elem.inc:157 | none | KEEP-new-type — op absent upstream |
| entry_store_bf16_bc | r4d_ds41_elem.inc:162 | none | KEEP-new-type — op absent upstream |
| router_scored_topk_f32_bc | r4d_ds41_elem.inc:167 | none | KEEP-new-type — op absent upstream (upstream's `router_topk`/`router_gemm_topk_scatter` are different ops) |
| router_scored_topk_vl_f32_bc | r4d_ds41_elem.inc:173 | none | KEEP-new-type — op absent upstream |
| ds41_vit_rope2d_bf16_bc | r4d_ds41_elem.inc:179 | none | KEEP-new-type — op absent upstream |
| ds41_pack3x3_bf16_bc | r4d_ds41_elem.inc:185 | none | KEEP-new-type — op absent upstream |
| ds41_span_rows_bf16_bc | r4d_ds41_elem.inc:191 | none | KEEP-new-type — op absent upstream |
| embed_lookup_planes_bf16_bc | r4d_ds41_elem.inc:197 | none | KEEP-new-type — op absent upstream |
| rmsnorm_rope_roundtrip_fp8_bf16_bc | r4d_ds41_elem.inc:207 | none | KEEP-new-type — op absent upstream |
| rmsnorm_rope_roundtrip_fp4_bf16_bc | r4d_ds41_elem.inc:213 | none | KEEP-new-type — op absent upstream |
| rope_rows_roundtrip_fp8_bf16_bc | r4d_ds41_elem.inc:219 | none | KEEP-new-type — op absent upstream |
| rope_rows_roundtrip_fp4_bf16_bc | r4d_ds41_elem.inc:226 | none | KEEP-new-type — op absent upstream |
| mhc_collapse_rmsnorm_bf16_bc | r4d_ds41_elem.inc:233 | none | KEEP-new-type — op absent upstream |
| mhc_post_collapse_rmsnorm_bf16_bc | r4d_ds41_elem.inc:239 | none | KEEP-new-type — op absent upstream |
| ds41_attn_sparse_sink_d512_bf16_bc | libr3d-bc/ds41_rows.cpp <- r4d_ds41_sparse.inc:32 (v2.9.0) | none | KEEP-new-type — op absent upstream |
| ds41_index_score_d128_bf16_bc | r4d_ds41_sparse.inc:45 | none | KEEP-new-type — op absent upstream |
| ds41_index_candidates_bc | r4d_ds41_sparse.inc:56 | none | KEEP-new-type — op absent upstream |
| ds41_index_topk_bc | r4d_ds41_sparse.inc:64 | none | KEEP-new-type — op absent upstream |
| gemm_nt_ggml_qk256_gemv_bc | libr3d-bc/ds41_rows.cpp <- r4d_ds41_ggml.inc:89 (v2.9.0) | none | KEEP-new-type — op absent upstream (GGUF-block GEMMs) |
| gemm_nt_ggml_qk32_gemv_bc | r4d_ds41_ggml.inc:97 | none | KEEP-new-type — op absent upstream |
| gemm_nt_ggml_qk256_tiled_bc | r4d_ds41_ggml.inc:102 | none | KEEP-new-type — op absent upstream |
| gemm_nt_ggml_qk32_tiled_bc | r4d_ds41_ggml.inc:109 | none | KEEP-new-type — op absent upstream |
| moe_gemm_ggml_qk256_gemv_bc | r4d_ds41_ggml.inc:115 | none | KEEP-new-type — op absent upstream |
| moe_gemm_ggml_qk32_gemv_bc | r4d_ds41_ggml.inc:124 | none | KEEP-new-type — op absent upstream |
| moe_gemm_ggml_qk256_tiled_bc | r4d_ds41_ggml.inc:130 | none | KEEP-new-type — op absent upstream |
| moe_gemm_ggml_qk32_tiled_bc | r4d_ds41_ggml.inc:137 | none | KEEP-new-type — op absent upstream |
| logits_gemm_ggml_qk256_gemv_bc | r4d_ds41_ggml.inc:144 | none | KEEP-new-type — op absent upstream |
| logits_gemm_ggml_qk32_gemv_bc | r4d_ds41_ggml.inc:150 | none | KEEP-new-type — op absent upstream |
| logits_gemm_ggml_qk256_tiled_bc | r4d_ds41_ggml.inc:155 | none | KEEP-new-type — op absent upstream |
| logits_gemm_ggml_qk32_tiled_bc | r4d_ds41_ggml.inc:161 | none | KEEP-new-type — op absent upstream |
| embed_lookup_ggml_qk256_bc | r4d_ds41_ggml.inc:167 | none | KEEP-new-type — op absent upstream |
| embed_lookup_ggml_qk32_bc | r4d_ds41_ggml.inc:174 | none | KEEP-new-type — op absent upstream |

### libr2d-bc (RDNA2 / gfx1030 — not an XTX library)

Upstream libr3d is never loaded on gfx1030; the "upstream" column answers the brief's literal question
(same op/type/shape in libr3d v2.10.1).

| our row | file:line | upstream row (v2.10.1) | verdict |
|---|---|---|---|
| moe_gemm_w4a8_bc | libr2d-bc/extra_rows.cpp:32 | moe_gemm_w4a8 (r3d_rows.cpp:2382) for `w4a8` only | KEEP-new-type — same 6 extra dtypes as the libr3d-bc twin; RDNA2 target |
| moe_gemm_i8a8_bc | libr2d-bc/extra_rows.cpp:38 | moe_gemm_i8a8 (r3d_rows.cpp:2393) — identical constraints | UNSURE — RDNA2 target (no stock conflict in practice); the XTX twin's fate (UNSURE above) does not bind this row |
| moe_gather_bf16_bc | libr2d-bc/extra_rows.cpp:45 | moe_gather_halo (r3d_rows.cpp:2332) — exact twin | DUPLICATE (measured, D3-2 as for the XTX row) — but RDNA2 target; the stock library does not run there, so the practical delete question is about the helper's own grouped kernel, not libr3d |
| gated_had_quant_fp8_bc | libr2d-bc/extra_rows.cpp:51 | gated_had_quant_fp8_bf16 (r3d_rows.cpp:2074) — n=128 only | UNSURE — as for the XTX twin; RDNA2 target |
| moe_gemm_w4a8_rows_bc | libr2d-bc/r2_w4_rows.hip:416 | none for `w4nl64a8h` (e4m3 activation; upstream's w4nl row needs i8 activation) | **KEEP-measured** — `docs/evidence/2026-12-06-rum26-w4-row/`: the row is 3–5x faster than the grouped row libr2 previously selected (1073 vs 4808 µs at 64 rows; 19903 vs 65496 µs at 2048) |

---

## Summary counts (108 registrations)

| Verdict | Count | Breakdown |
|---|---:|---|
| KEEP-new-type | 63 | 11 host collectives (p2p=0 wire), 4 b16i8 rows (attn decode+prefill gqa6, kv_store_page16, qk_norm_rope_gate_kv_store_page16), 2 h256 gqa12 fp8kv attn rows (decode+prefill), kv_store_fp8, gate_quant_fp8 + had_quant_act_fp8 (general-n forms upstream lacks), 2 gemm_nt_q_multi, 39 DeepSeek ds41 rows, moe_gemm_w4a8 ×2 components (6 extra dtypes) |
| KEEP-measured | 13 | gated_quant_fp8, had_quant_act_i8g, quant_act_i8g, gdn_recurrent_update, gemm_bf16_nt_m16, gemm_i8a8_nt_m16, gemm_iq8r_nt_m16, gemm_nt_q_iq8r_halo_tiled, hc_read_e4m3, hc_read_e4m3_general, moe_gemm_w4a8i8, moe_gemm_w4a8_gemv, moe_gemm_w4a8_rows (libr2d) |
| DUPLICATE | 24 | 8 attn twins, 5 quant/had twins, 4 gdn/dense/prefetch, gemm_w2a8 + gemm_iq8r_tiled, hc_read_bf16, rmsnorm_had_quant_iq8r, moe_gemm_iqr, moe_gather_bf16 ×2 components; **4 carry measured stock wins** (D3-2): hc_write_read_e4m3, logits_gemm_i8, moe_gather_bf16 ×2 |
| UNSURE | 8 | gated_had_quant_fp8 ×2, gemm_i8a8_tiled, gemm_i8a8_row, moe_gemm_bf16, moe_gemm_i8a8 ×2, router_gemm_topk_scatter_bf16 |

(Tallied programmatically from the table above: 63 + 13 + 24 + 8 = 108.)

**Bottom line for the owner's question.** Upstream libr3d v2.10.1 already provides, for the same
op/type/shape, **24 of our rows** (DUPLICATE) — most of them exact twins that v2.10.x added (the h128/h256
bf16kv and i8/gqa8-bs4 attention rows, the hc e4m3 family, the moe_gather/moe_gemm_iqr family, the quant
rows) — of which 4 have a *measured* stock win already on record (`logits_gemm_i8_bc`, `moe_gather_bf16_bc`
in both components, `hc_write_read_e4m3_bc`; the project already deleted 12 further D3-2 duplicates from
main). **Nothing upstream provides** for the bf16_i8 rows (the owner's new type), the p2p=0 host-mailbox
collectives, the h256 fp8-kv bands, the 39 DeepSeek ops, and the two `gemm_nt_q_multi` rows. 13 rows carry a
measured own-side speed-up (D3-2 at the v2.9.x pin, plus the W4 rows). The 8 UNSURE rows are all "upstream
twin exists but the only measurement either never ran or rested on the old pin's tierexec selection" — each
names the follow-up (re-measure at the v2.10.1 pin).
