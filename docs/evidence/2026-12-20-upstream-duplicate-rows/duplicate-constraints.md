# Constraint check: do the DUPLICATE upstream rows really accept our rows' shapes?

**Input:** `duplicate-kernels.md` (this folder), every **libr3d-bc** row marked DUPLICATE (23 rows).
For each, our row's constraint list and the cited upstream row's constraint list (v2.10.1,
`up-r3d-2.10.1/libr3d/`) are compared one constraint at a time: shapes (M, N, K, heads, gqa, block,
window), dtypes, device facts (p2p), flags.

**Verdict key**

- **COVERS** — every shape/dtype/flag our row accepts, the cited upstream row(s) accept too (our
  acceptance set ⊆ upstream's).
- **NARROWER** — the cited upstream row is narrower than ours: a constraint named, with the exact
  values ours serves that upstream does not. Such a row is *not* a safe delete until the uncovered
  band is accounted for (deleted, or covered by another upstream row — which is then named).

Reads are narrow (grep -n/-A on the constraint arrays), per the lead's instruction. Batches of four
rows; each batch's verdicts are written before the next rows are read.

---

## Batch 1 — decode attention (4 rows)

Our arrays: `libr3d-bc/attn_decode_rows.cpp` `k_attn_decode_*` (:24–:43). Upstream arrays:
`r3d_rows.cpp` `cAttnFp8Decode` (:1321), `cAttnDecodeH128G4Bf16` (:1182), `cAttnDecodeH128G8I8` (:1191),
`cAttnDecodeH256G6Bf16` (:1174).

### 1. attn_decode_h128_gqa4_bf16kv_bc — **COVERS**
Ours (8 constraints): window>=0, head_dim=128, gqa=4, block_size=16, causal>=0, q_len<=16, q_dtype bf16,
kv_dtype bf16. Upstream `attn_decode_h128_gqa4_bf16kv` (r3d_rows.cpp:2892, cAttnDecodeH128G4Bf16):
identical, constraint for constraint. Exact twin.

### 2. attn_decode_h128_gqa4_fp8kv_bc — **COVERS**
Ours (8): window>=0, head_dim=128, gqa=4, block_size=16, causal>=0, q_len<=16, q_dtype bf16,
kv_dtype fp8_e4m3. Upstream `attn_paged_fp8_decode` (r3d_rows.cpp:2580, cAttnFp8Decode) constrains only:
q_dtype bf16, kv_dtype fp8_e4m3, head_dim=128, q_len<=16 — gqa, block_size, window and causal are
unconstrained, so it accepts gqa=4/bs16/any-window/any-causal. Coverage is via the generic h128-fp8 row,
not a geometry twin. (fp8 KV is being retired from XTX serving, RUM55; noted in the fp8 section below.)

### 3. attn_decode_h128_gqa8w_i8_bc — **NARROWER**
Ours (8): window>=1, head_dim=128, gqa=8, block_size=16, **causal>=0**, q_len<=8, q_dtype
bf16, kv_dtype i8. Upstream `attn_decode_h128_gqa8w_i8` (r3d_rows.cpp:2904, cAttnDecodeH128G8I8):
window>=1, head_dim=128, gqa=8, block_size=16, **causal=1**, q_len>=1, q_len<=8, q_dtype bf16, kv_dtype
i8. The one difference: **`causal`** — ours serves `causal=0` (non-causal sliding-window decode, window
>= 1); upstream accepts only `causal=1`. Everything else matches (our row has no explicit `q_len>=1`
floor; q_len is a positive count in the engine's fact domain, so no real gap). Not a safe delete until
the causal=0 band is accounted for (no other upstream row covers h128/gqa8/i8 — the generic i8 rows are
h256-only).

### 4. attn_decode_h256_gqa6_bf16kv_bc — **COVERS**
Ours (8): window=0, head_dim=256, gqa=6, block_size=16, causal=1, q_len<=10, q_dtype bf16, kv_dtype
bf16. Upstream `attn_decode_h256_gqa6_bf16kv` (r3d_rows.cpp:2871, cAttnDecodeH256G6Bf16): identical,
constraint for constraint. Exact twin.

## Batch 2 — remaining attention (4 rows)

Our arrays: `attn_gqa8_bs4_rows.cpp` `k_prefill_i8` (:15), `k_decode_i8` (:20), `k_decode_ghq_i8` (:26);
`attn_prefill_rows.cpp` `kP_bf16kv` (:18). Upstream arrays: `r3d_rows.cpp`
`cAttnDecodeH256G8Bs4I8` (:1295), `cAttnPrefillH256G6Bf16` (:1170), `cAttnPrefillH256G8Bs4I8` (:1287),
`cAttnDecodeGqH256G8Bs4I8` (:1303).

### 5. attn_decode_h256_gqa8_bs4_i8_bc — **COVERS**
Ours (8): window=0, head_dim=256, gqa=8, block_size=4, causal>=0, q_len<=8, q_dtype bf16, kv_dtype i8.
Upstream `attn_decode_h256_gqa8_bs4_i8` (r3d_rows.cpp:2983, cAttnDecodeH256G8Bs4I8): identical,
constraint for constraint. Exact twin.

### 6. attn_prefill_h256_gqa6_bf16kv_bc — **COVERS**
Ours (7): window=0, head_dim=256, gqa=6, block_size=16, causal=1, q_dtype bf16, kv_dtype bf16 (no q_len —
varlen prefill). Upstream `attn_prefill_h256_gqa6_bf16kv` (r3d_rows.cpp:2865, cAttnPrefillH256G6Bf16):
identical, constraint for constraint. Exact twin.

### 7. attn_prefill_h256_gqa8_bs4_i8_bc — **COVERS**
Ours (7): window=0, head_dim=256, gqa=8, block_size=4, causal=1, q_dtype bf16, kv_dtype i8. Upstream
`attn_prefill_h256_gqa8_bs4_i8` (r3d_rows.cpp:2989, cAttnPrefillH256G8Bs4I8): identical, constraint for
constraint. Exact twin.

### 8. attn_decode_ghq_h256_gqa8_bs4_i8_bc — **COVERS**
Ours (10): window=0, head_dim=256, gqa=8, block_size=4, causal>=0, q_len<=8, q_dtype bf16, kv_dtype i8,
group=128, act in "sigmoid". Upstream `attn_decode_ghq_h256_gqa8_bs4_i8` (r3d_rows.cpp:3007,
cAttnDecodeGqH256G8Bs4I8): identical, constraint for constraint. Exact twin.

## Batch 3 — gate/gated had-quant (4 rows)

Our arrays: `fused_quant_rows.cpp` `k_gate_had_quant_i8g` (:17), `k_gate_had_quant_iq8r` (:21),
`k_gated_had_quant_i8g` (:29), `k_gated_had_quant_iq8r` (:33). Macro values (pinned libr4d,
`r4d_args.h`:237–241): `R4D_I8_GROUP = 128`, `R4D_I8_GROUP_WIDE = 256`. Upstream arrays: `r3d_rows.cpp`
`cGateHadQuantI8g` (:808), `cHadQuantI8gWide` (:813, shared by the iq8r rows), `cHadQuantFp8` (:801),
`cGatedHadQuantI8gMg` (:806).

### 9. gate_had_quant_i8g_bc — **COVERS**
Ours (3): n % 128, group = 128, dtype bf16. Upstream `gate_had_quant_i8g_bf16` (r3d_rows.cpp:2124,
cGateHadQuantI8g): dtype bf16, group = 128, n % 128. Identical, constraint for constraint. Exact twin.

### 10. gate_had_quant_iq8r_bc — **COVERS**
Ours (3): n % 256, group = 256, dtype bf16. Upstream `gate_had_quant_iq8r` (r3d_rows.cpp:2130,
cHadQuantI8gWide): dtype bf16, group = 256, n % 256. Identical, constraint for constraint. Exact twin
(upstream shares the one wide-group array between the gate_ and gated_ iq8r rows).

### 11. gated_had_quant_i8g_bc — **COVERS** (via the union of two upstream rows)
Ours (3): n % 128, group = 128, dtype bf16 — no n floor, so the band is n ∈ {128, 256, 384, …}.
Upstream row 1 `gated_had_quant_i8g_bf16` (r3d_rows.cpp:2104, cHadQuantFp8): dtype bf16, group = 128,
**n = 128**. Upstream row 2 `gated_had_quant_i8g_g128_bf16` (r3d_rows.cpp:2110, cGatedHadQuantI8gMg):
dtype bf16, group = 128, n % 128, **n >= 256**. Union = {128} ∪ {256, 384, …} = our band exactly.
Neither upstream row alone covers ours (row 1 misses n > 128; row 2 misses n = 128), but together they
cover every shape ours accepts. Both run the same op (`gated_had_quant_i8g`), so deleting ours leaves the
band served.

### 12. gated_had_quant_iq8r_bc — **COVERS**
Ours (3): n % 256, group = 256, dtype bf16. Upstream `gated_had_quant_iq8r` (r3d_rows.cpp:2116,
cHadQuantI8gWide): dtype bf16, group = 256, n % 256. Identical, constraint for constraint. Exact twin.

## Batch 4 — rmsnorm-quant, GDN conv, w2a8 (4 rows)

Our arrays: `fused_quant_rows.cpp` `k_rmsnorm_had_quant_iq8r` (:41); `dense_gdn_rows.cpp`
`k_gdn_conv_recurrent_update_k128_v128_bf16` (:59), `k_gdn_conv_recurrent_update_had_k128_v128_bf16`
(:63), `k_gemm_w2a8_nt` (:71). Macro values: `R4D_I8_GROUP_WIDE = 256` (pinned libr4d `r4d_args.h`:241),
`R4D_W2_GROUP = 128` (`r4d_args.h`:231), upstream `R3D_FP8_BLOCK = 128` (`r3d_args.h`:274). Upstream
arrays: `r3d_rows.cpp` `cRmsHadQuantI8gWide` (:815), `cGdnConvUpdW4` (:859), `cGdnConvRecurrent` (:863),
`cGemmQW2A8` (:1340), `cGemmQW2A8Tiled` (:1349).

### 13. rmsnorm_had_quant_iq8r_bc — **NARROWER**
Ours (3): n % 256, group = 256, dtype bf16 — the band is n ∈ {256, 512, 768, …}. Upstream
`rmsnorm_had_quant_iq8r` (r3d_rows.cpp:2142, cRmsHadQuantI8gWide): dtype bf16, group = 256, n % 256,
**n >= 512**. The one difference: **`n`** — ours serves **n = 256** (single 256-wide group per row);
upstream requires n >= 512 and accepts nothing at n = 256. No other upstream `rmsnorm_had_quant_i8g`-op
row covers n=256/group=256 (the i8g row, cRmsHadQuantI8g :810, is group=128, n%128, n>=384). A delete
would drop the n=256 band unless it is unused (D3-0 counted this row's 6 shipped bands as stock-covered —
apparently none is n=256; the band's actual use should be confirmed before deleting).

### 14. gdn_conv_recurrent_update_k128_v128_bf16_bc — **COVERS**
Ours (5): head_k=128, head_v=128, conv_width=4, q_len>=1, q_len<=8. Upstream
`gdn_conv_recurrent_update_k128_v128` (r3d_rows.cpp:2462, cGdnConvUpdW4): q_len>=1, head_k=128,
head_v=128, conv_width=4 — **no q_len ceiling**. Ours is the strict subset q_len 1..8 ⊆ q_len >= 1.

### 15. gdn_conv_recurrent_update_had_k128_v128_bf16_bc — **COVERS**
Ours (5): head_k=128, head_v=128, conv_width=4, q_len>=1, q_len<=8. Upstream
`gdn_conv_recurrent_update_had_k128_v128_bf16` (r3d_rows.cpp:2468, cGdnConvRecurrent): q_len>=1,
head_k=128, head_v=128, conv_width=4 — no q_len ceiling. Same subset relation as 14.

### 16. gemm_w2a8_nt_bc — **COVERS** (via the union of two upstream rows)
Ours (4): K % 128, N % 16, group = 128, dtype w2a8 — no M constraint, so any M (M >= 1 implicit).
Upstream row 1 `gemm_nt_q_w2a8_m16` (r3d_rows.cpp:3074, cGemmQW2A8): dtype w2a8, group = 128,
**M 1..16**, K % 128, N >= 1. Upstream row 2 `gemm_nt_q_w2a8_tiled` (r3d_rows.cpp:3080,
cGemmQW2A8Tiled): dtype w2a8 (and w4a8_asym), group = 128, **M >= 17**, K % 128, N unconstrained.
Union: any M, K % 128, group 128, w2a8, any N — every shape ours accepts (any M, N % 16 ⊆ any N).
Both rows are the same op (`gemm_nt_q`), so the band stays served without ours.

## Batch 5 — prefetch, iq8r-tiled GEMM, hc_read_bf16, moe_gemm_iqr (4 rows)

Our arrays: `dense_gdn_rows.cpp` `k_prefetch` (:75); `i8a8_rows.cpp` `kIq8rTiled` (:28, builder row
:62); `hc_rows.cpp` `k_hc_read_bf16` (:22); `moe_iqr_rows.cpp` `kMoeIqr` (:9). Upstream: `r3d_rows.cpp`
`cPrefetch` (:798), `cHcRead` (:1709), `cMoeGemmIqr` (:887); `r3d_i8_gemm_rows.h`
`halo_iq8r_tiled_constraints` (:67).

### 17. prefetch_bc — **COVERS**
Ours (1): bytes >= 1. Upstream `prefetch` (r3d_rows.cpp:2062, cPrefetch): bytes >= 1. Identical.

### 18. gemm_iq8r_tiled_bc — **COVERS**
Ours (4): K % 256, N % 128, group = 256, dtype i8a8h — no M constraint (any M). Upstream
`gemm_nt_q_iq8r_halo_tiled` (r3d_i8_gemm_rows.h:71, halo_iq8r_tiled_constraints): dtype i8a8h, group =
256, M >= 1, K >= 256, K % 256, N >= 128, N % 128. The upstream's extra floors (M>=1, K>=256, N>=128) are
implied by our row's DIV constraints and the engine's positive fact domain, so the bands coincide.

### 19. hc_read_bf16_bc — **COVERS**
Ours (10): M >= 1, n % 128, n <= 7552, hc 2..4, lowrank >= 1, group <= 128, inject <= 1, dtype bf16,
mix bf16. Upstream `hc_read_bf16` (r3d_rows.cpp:3381, cHcRead): identical, constraint for constraint.
Exact twin.

### 20. moe_gemm_iqr_bc — **COVERS**
Ours (9): M >= 1, N % 16, K % 128, n_expert 1..512, top_k >= 1, group = 128, dtype i8a8h,
a_group in {128, 256}. Upstream `moe_gemm_iqr` (r3d_rows.cpp:2349, cMoeGemmIqr): M >= 1, N % 16, K %
128, n_expert 1..512, top_k >= 1, group = 128, dtype i8a8h, **a_group >= 128 and a_group <= 256** (a
range, not a set). Upstream's a_group range contains ours' two values; every other constraint matches.
Ours ⊆ upstream.

## Batch 6 — moe_gather, logits_gemm_i8, hc_write_read (3 rows)

Our arrays: `moe_bf16_rows.cpp` `k_moe_gather_bf16` (:24); `registry.cpp` `kLogitsI8Constraints` (:76,
row at :77); `hc_rows.cpp` `k_hc_write_read_e4m3` (:30). Upstream: `r3d_rows.cpp` `cMoeGather` (:911),
`cLogitsGemmI8` (:942), `cHcReadE4m3` (:1714).

### 21. moe_gather_bf16_bc — **COVERS**
Ours (4): M >= 1, n >= 1, top_k >= 1, dtype bf16. Upstream `moe_gather_halo` (r3d_rows.cpp:2332,
cMoeGather): M >= 1, n >= 1, top_k >= 1, dtype bf16. Identical, constraint for constraint. Exact twin.
(The plain `moe_gather` row, r3d_rows.cpp:2320, carries the same array.)

### 22. logits_gemm_i8_bc — **COVERS**
Ours (2): n_embd % 128, dtype bf16. Upstream `logits_gemm_i8` (r3d_rows.cpp:3126, cLogitsGemmI8):
n_embd % 128, dtype bf16. Identical, constraint for constraint. Exact twin.

### 23. hc_write_read_e4m3_bc — **COVERS**
Ours (10): M >= 1, n % 512, n <= 7552, hc 2..4, lowrank % 64, lowrank <= 512, group <= 128, inject <=
1, dtype bf16, mix e4m3. Upstream `hc_write_read_e4m3` (r3d_rows.cpp:3399, cHcReadE4m3): identical,
constraint for constraint (upstream shares the one array between the hc_read_e4m3 and
hc_write_read_e4m3 rows). Exact twin.

---

## Totals

| | |
|---|---|
| Rows checked | 23 (every libr3d-bc DUPLICATE row in duplicate-kernels.md) |
| COVERS | 21 — 19 by a single cited upstream row (#2 via the generic h128-fp8 decode row, not a geometry twin; #20's cited row is a strict superset on a_group; the rest exact constraint twins), 2 by the union of two upstream rows of the same op (#11 gated_had_quant_i8g: n=128 row + n>=256 row; #16 gemm_w2a8_nt: M<=16 row + M>=17 row) |
| NARROWER | 2 — see below |

**The two NARROWER rows (not safe deletes as cited):**

1. **attn_decode_h128_gqa8w_i8_bc** (duplicate-kernels.md #3) — upstream `attn_decode_h128_gqa8w_i8`
   requires **causal = 1**; ours accepts **causal = 0** with window >= 1 (non-causal sliding-window
   decode). No other upstream row covers h128/gqa8/i8, so deleting ours drops that band.
2. **rmsnorm_had_quant_iq8r_bc** (duplicate-kernels.md #13) — upstream `rmsnorm_had_quant_iq8r`
   requires **n >= 512**; ours accepts **n = 256** (n % 256, group 256). No other upstream row of the
   `rmsnorm_had_quant_i8g` op covers n = 256 at group 256. D3-0 counted this row's 6 shipped bands as
   stock-covered, so the n = 256 band is likely unused — confirm before deleting.

---

## Kept rows whose only reason is "upstream lacks an fp8 form" — NOT keeps (fp8 is being retired)

From the whole report, the rows whose KEEP verdict rests solely on upstream having no fp8-e4m3 row are:

| row | file:line | kept because |
|---|---|---|
| attn_decode_h256_gqa12_fp8kv_bc | libr3d-bc/attn_gqa12_rows.cpp:31 | no h256 fp8-kv attn row upstream |
| attn_prefill_h256_gqa12_fp8kv_bc | libr3d-bc/attn_gqa12_rows.cpp:25 | no h256 fp8-kv attn row upstream |
| kv_store_fp8_bc | libr3d-bc/kv_store_rows.cpp:29 | no fp8-e4m3 kv_store row upstream (upstream's are i4r/i6r) |

With fp8 KV retired from XTX serving (RUM55; #3232/#3235/#3239), these three are not keeps: the form
they uniquely provide is being deleted from the deployment. (The gqa6-fp8kv attn rows in the same
situation are already gone from this worktree.) Adjacent, for the same reason if the fp8 *serving*
retirement extends past KV: `gate_quant_fp8_bc` and `had_quant_act_fp8_bc` were kept for a shape gap
(upstream lacks the op / the general-n form), not for a missing form — they fall out only if their
consuming graphs are retired too.
