---
id: GLM11
order: 0
plan: run-glimmer-tp3
state: pending
created-at: '2026-12-21T06:59:33.502703+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-2
priority: P1
work: L
---

# Retire the gfx11 shim: native gfx1100 code for every libr4d unit still built through it

## Description

Owner rule (2026-12-21): we should not be using shims anymore. Every device unit that bigcherry builds from libr4d text through engines/radiance/shim (bc_gfx11_compat.h, bc_gfx11_i8.h, bc_gfx11_fp8.h, bc_gfx11_attn.h, bc_attn_native.h, bc_attn_fp8_f16.h, bc_moe_native.h, r3_compat.h) is replaced by native gfx1100 code: our own source in our components, or .rw block rules, never copied upstream text. The shim costs a layout conversion around every gfx12 matrix instruction (gfx11_compat.h:192-210: operand fragment conversions, WMMA into a zero accumulator, accumulator conversion, separate add: about 12 cross-lane moves and an extra add per 16x16x16 WMMA). Where a unit was already rewritten native (int8 GEMM, MoE W4, hc_bf16) the cost is gone; the units below are not.

## Steps

1. Glimmer global prefill attention (attn_h128_gqa16 and gqa8: r4d_attn_paged_gqa8.hip body): launch-site block that selects the existing native kernel form (rad0051 O_R3NATIVE) for the h128 launches; then the sliding-window unit (r4d_attn_paged_window.hip, own WMMA kernel; needs an owned native kernel or .rw blocks). Byte-compare each against the shim form on the unit harness (q_len 16/1373/2048; window 2048/0; i8 KV), then kbench --graph speed at 32K/128K, then one card window. 2. Fused quant/norm and kv_store units (rmsnorm_had_quant_i8g, qk_norm_rope_gate, model_bf16): not WMMA, so the shim cost is smaller; check each for gfx12-only instructions routed through bc_gfx11_compat.h and replace with the gfx11 instruction. 3. Qwen4 gqa8 bs4 and Flash-Next gqa12 attention units (same native launch-site pattern as step 1). 4. Dense GEMM/GDN units (s09_gdn_scan, s09_gdn_rec), ds41 and ggml WMMA units, logits_i8, moe_iqr: native rewrite per unit, ordered by share of the profiles. 5. Remove each shim header include and the header when the last unit leaves it.

## Detailed Solution & Technical Design

### First unit: int8 GEMM on gfx1100 (i8a8 with the 8a8 prefill header)

What it still takes from the shim (compile without the include: every error is one of these): the vector types bcg_i2/i4/i8, bcg_lane(), bcg_bytes_12_to_11() (2 call sites: rebuilds a gfx11 16-byte WMMA row from a gfx12 8-byte fragment by a lane exchange) and bcg_acc_i32_11_to_12() (3 call sites: permutes the gfx11 int32 accumulator into the gfx12 layout before the fold). No gfx12 instruction is emulated any more; what remains is gfx12 data layout carried on gfx11.

Design: the native gfx11 path loads and folds in gfx11 layout. Changes live in libr3d-bc/native/*.rw (the one upstream source, a gfx11 branch per block); the gfx1201 text is untouched.

```
# operands: each lane owns a whole 16-byte row, so load it, do not rebuild it from two fragments
row(lane, ks) = load 16 bytes at weight_base + tile(lane & 15) + 16*ks      # k 0..15, gfx11 B order (0-3, 8-11, 4-7, 12-15 as the WMMA takes them)
A side: the same 16-byte row from the staged activations, k order matched to B

# accumulate: stay in the gfx11 int32 layout for the whole scale group (already done in kpar_mma11_128_gfx11_bc)
# fold: index the output by the gfx11 accumulator slot directly
for slot s of this lane: (m, n) = gfx11_acc_slot(lane, s); out[m][n] += float(acc11[s]) * sA[m] * sB[n]
# no permutation back to the gfx12 slot order; scales are read by (m, n), so they follow the slot
```

The component keeps only gfx11 names for gfx11 operations (ds_bpermute where a kernel needs a neighbour's value for its own sake); no function named for a gfx12 form, no type from engines/radiance/shim, and the i8a8 wrapper drops its bc_gfx11_i8.h line.

Order of work: (1) the two tiled and GEMV forms in r4d_gemm_i8a8.hip.rw, (2) the prefill header rule, (3) remove the include.

## Code Samples & Guidance



## Files

engines/radiance/shim/*, engines/radiance/components/libr3d-bc/CMakeLists.txt (wrappers: attn h256_gqa6/gqa8_bs4/geo units h128_gqa4,gqa2w,gqa4w,gqa8w,h256_gqa2/h128_gqa8/h128_gqa16/window/qsa/gqa12, quant_vit, kv_store model_bf16 and qk_norm, dense gdn s09_*, hc, ds41, collectives, fused_quant, logits_i8, moe_iqr, i8a8), libr3d-bc/native/*.rw (existing: attn h256_gqa6, gemm_8a8_prefill, gemm_i8a8, hc_bf16, moe), libr2d-bc (r3_compat.h include for had_quant, moe, fused units), libr4d-bc (r3_groups.cmake; gfx1100 and gfx1201 device passes), moe-remote (helper includes of shim)

## Validation

Per unit: byte-identical output to the shim form on the unit harness for the serving shapes (not just close), then rad-kbench --graph speed, then a card window under the lead. No auto-merge on a unit until the harness shows byte-identical.

First unit (int8 GEMM). Smallest disproving test: rad-kbench on one XTX, every int8 and IQ8R gemm_nt_q row of libr3d-bc at the shapes the declarations show, ragged M, output hashed against the current build: bit-identical (int32 sums are exact, so any difference is a layout bug). Then timing of the same rows, repeated runs, against the current build. Card-free: the unit compiles without any shim include, no bcg_ symbol in the composed source, register and spill records reported. Stop rule: any differing byte, or a row slower beyond the repeat spread, stops the unit; it is fixed or the native path is not taken and the measurement is recorded here. The wrapper's include is removed only when both pass.

## Effort & Risk



## Standards



## Acceptance Criteria

No wrapper in the four components includes a shim header; shim headers deleted; every row's output byte-identical to the pre-change build on the harness; speed not lower on any serving row.
- 2026-12-21T06:59:52.394935+00:00 (updated-by): Updated: section:description, section:steps, section:files, section:validation, section:acceptance-criteria

## Notes

2026-12-21 (AEDT) INVENTORY from engines/radiance/components/*/CMakeLists.txt (wrappers include bc_gfx11_compat.h unless noted). ALREADY NATIVE (no per-op conversion): libr3d-bc native/r4d_gemm_i8a8.hip.rw and r4d_gemm_8a8_prefill.h.rw (int8 GEMM, Glimmer 40% of 32K prefill), r4d_moe.hip.rw (MoE W4, Flash-Next/Qwen4), r4d_hc_bf16.hip.rw, and the attention h256_gqa6 prefill/decode launch site (O_R3NATIVE, attn_native default on; Qwen 27B). THROUGH THE SHIM, NO REWRITE: (a) libr3d-bc attention: attn_h128_gqa16 (Glimmer global prefill+decode; 11% of 32K, 34% of 128K prefill), attn_window (Glimmer sliding layers, own scalar+WMMA kernel; 5.5% of 32K), attn_h128_gqa8 (MiniCPM5-2B/Glimmer gqa8 global), attn_h256_gqa8_bs4 (Qwen4), attn_h256_gqa12 and qsa pair (Flash-Next), geo units h128_gqa4/gqa2w/gqa4w/gqa8w/h256_gqa2 (LFM/Gemma-class). (b) libr3d-bc non-attention: quant_vit/had_quant_act_fp8 and fused_quant (rmsnorm_had_quant_i8g, 6.9% of Glimmer 32K), kv_store units model_bf16 and qk_norm_rope_gate (norm/rope ~3%), dense/GDN units s09_gdn_scan and s09_gdn_rec (27B/Flash-Next linear-attention), ds41 elem/sparse/ggml/ggml_mr/ggml_wmma, logits_i8 (Glimmer head), moe_iqr, collective units (all-reduce, 40% of Glimmer 32K; asm-only conversion rule, no WMMA), hc units. (c) libr2d-bc: had_quant_act_fp8, moe unit and fused unit via -include r3_compat.h (gfx10.3 cards). (d) libr4d-bc: shim/r3_groups.cmake and device passes for gfx1100/gfx1201 (IQR GEMM/embed/vocab rows are owned bc_ sources). (e) moe-remote: helper includes shim for bc_helper_config only. Profile shares exist only for Glimmer here (glimmer 32K/128K profiles); the 27B, Flash-Next and Qwen4 shares are not in hand: take them from their current profile-ops runs before ordering steps 3-4. ORDER: 1 Glimmer attention (global then window), 2 fused quant and kv_store (check for gfx12-only instructions first, since no WMMA there), 3 Qwen4/Flash-Next attention (same launch-site pattern), 4 GDN and ds41 WMMA units by share.

2026-12-21 (AEDT) step 1, Glimmer global int8 prefill: done on the harness. The exact native form (O_R3EXACT: add-after accumulate, key-order row sum, CONTIG k order) is byte-identical to the shim on every case and takes 35.4 ms against 76.9 ms at q2048/ctx131072. Plain native (lossy by rounding) was not taken. The sliding-window row stays on the shim: the prefill kernel with a window floor is a different algorithm and cannot be exact. Serving check pending. Evidence: docs/evidence/2026-12-21-glm11-exact-native-attention. Next: an exact native form of the window kernel.

2026-12-22 (AEDT) window row, serving check S3 (two 7900 XTX, Glimmer IQ8R TP2, int8 KV): PASS. Greedy text, tokens and logprobs identical to the shim build on all 5 prompts (up to 110526 tokens); prefill 32K 1616 to 1649 tok/s, 128K 1731 to 1764 tok/s; 260K session 217.3 to 213.6 s; 0 GPU fault lines. About 2 % at serving level. Evidence: docs/evidence/2026-12-21-glm11-exact-native-window.

2026-12-22 00:25 (AEDT) perf reading, Gate E PASS on installed release bc-radiance 2110.3.0 (has no native window row), layout glimmer15-tp2-xtx-iq8r: decode 248.0 tok/s, prefill at about 1K tokens 1764 tok/s; load easy 253.9 tok/s at 1 stream and 528.8 at 8, real 118.2 and 273.6; repeat 4/4, 0 failed. Same run for comparison: Qwen4 TP2 IQ8R decode 251.9, prefill 5933; 27B TP3 Q8 decode 219.7, prefill 2721; Flash-Next 4 GPU decode 149.9, prefill 3867.

2026-12-22 (AEDT) recorded from window Q2 (2026-12-21, two 7900 XTX, stock power, int8 KV, corpus of 146329 positions, reference = the shim build): the run-to-run floor is 0; the native global-attention build of that window scores KLD mean 0.002980, median 0.000369, p99 0.02653, p99.9 0.10926, top-1 agreement 98.20%, perplexity ratio 0.999926. It is non-zero, so that build was not the exact form; the exact form that shipped is byte-identical to the shim. The 56 GB reference was deleted after this note.

2026-12-22 (AEDT) gqa-8 global int8 prefill (the eight-head rows of a three-rank split) takes the exact native form: byte-identical to the shim on the unit harness, q2048/ctx131072 38.95 to 19.17 ms, q2048/ctx32768 10.69 to 4.92 ms, no spill. Evidence: docs/evidence/2026-12-22-glm11-exact-gqa8. Three-card engine check queued. Beside it, GLM10's pipelined prefill on the same three-card layout (same build, pipeline off to on): 32K 1761 to 2198 tok/s, 128K 1387 to 1487 tok/s. Not covered: bf16 KV, gqa-8 decode rows, attn_prefill_h128_gqa8w.

2026-12-23 INVENTORY against reach (no-shim owner direction: shared source means native per-card paths; no compat header, forced include or wrapper). Reach = rows chosen on gfx1100 engine ranks in 50 declarations (every shipped config plus the served local ones; NemoChonk and the two-card lossy-wire 27B still to declare). Not covered by declare: vision towers, KV store/restore paths, helper ranks, collectives that need measured links.

| Order | Unit (libr3d-bc unless named) | Shim headers | Rows reached, models | Known share |
|---|---|---|---|---|
| 1 | int8 GEMM: i8a8 + 8a8 prefill | i8, compat | gemm_i8a8_*, gemm_iq8r_nt_m16_bc, halo tiled; Glimmer, 27B, Qwen4, Flash-Next | ~40% of Glimmer 32K prefill |
| 2 | attention h128 gqa8/gqa8w/gqa16/window/qrow | compat, i8, fp8, attn, attn_native, fp8_f16 | attn_*_h128_*_i8_bc; Glimmer (gqa8w also Qwen4) | unknown |
| 3 | attention h256 gqa6, h128 gqa4, h256 gqa8_bs4 | same | 27B (gqa6, gqa4), Qwen4 (gqa8_bs4) | unknown |
| 4 | logits int8 | compat, i8, fp8 | logits_gemm_i8_bc; all five models | unknown |
| 5 | dense GDN, prefetch, quantiser and gate rows | compat, i8, fp8, attn | gdn_*, gated_*, gate_*, *had_quant*, gemm_bf16/w2a8; Qwen, Flash-Next, Glimmer | unknown |
| 6 | routed experts: moe, moe_iqr, w4 gemv | compat, i8 | moe_gemm_*, moe_gather_bf16, router; Flash-Next, Qwen4 | unknown |
| 7 | hc_read, hc_pristine | compat | hc_*; Qwen4, Flash-Next | unknown |
| 8 | IQR GEMM (libr4d-bc source, built into libr3d-bc) | i8 | bc_gemm_iqr_*; Qwen4, 27B prefill | unknown |
| 9 | libr2d-bc units | r3_compat.h (forced include) | gfx1030 helper only; not in declare | unknown |

No declaration reached (deletion candidates, only after the uncovered paths above are checked): ds41 elem/sparse/ggml/ggml_mr/ggml_wmma (no DeepSeek config is shipped: owner's call), attention gqa12, h128 gqa3, h256 gqa2, gqa2w, gqa4w, qsa pair, fused_quant. Not to be judged from declare: ar_* collectives, quant_vit, kv_store.

Shares marked unknown need one profiled prefill and decode run per model; they reorder rows 2 to 8 only.

## Change Log

- 2026-12-21T06:59:33.502703+00:00 (created-by): Created by bigcherry-2
- 2026-12-21T07:00:06.526486+00:00 (updated-by): Updated: section:notes
- 2026-12-21T09:07:55.164076+00:00 (updated-by): Updated: section:notes
- 2026-12-21T13:13:34.689109+00:00 (updated-by): Updated: section:notes
- 2026-12-21T13:25:37.352239+00:00 (updated-by): Updated: section:notes
- 2026-12-22T14:29:30.878913+00:00 (updated-by): Updated: section:detailed_solution, section:validation, section:notes
