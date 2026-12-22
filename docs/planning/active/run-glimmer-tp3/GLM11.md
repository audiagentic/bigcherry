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

Owner rule (2026-12-21, restated 2026-12-23): no shims and no facades. Shared source means one kernel source with a native path for each card, chosen at compile time (docs/reference/engines/radiance/KERNEL_LIBRARIES.md rule 2). Scope is every kernel unit BigCherry builds through an imitation: headers in engines/radiance/shim (bc_gfx11_compat.h, bc_gfx11_i8.h, bc_gfx11_fp8.h, bc_gfx11_attn.h, bc_attn_native.h, bc_attn_fp8_f16.h, bc_moe_native.h, r3_compat.h), forced includes, and wrapper units that compile another card's text. That covers libr3d-bc (19 build lines include bc_gfx11_compat.h), libr2d-bc (r3_compat.h forced into its units), hc_read, had_quant_act_fp8 and the gfx1100 path of the IQR source, not only attention. The shim costs a layout conversion around each gfx12 matrix instruction; native global attention for Glimmer ran about twice as fast on the harness.

## Steps

1. Inventory (card-free, first): every shimmed unit with its headers, the operations and configs that reach it, and its share of step or prefill time where a profile exists (else 'not measured').
2. Delete units no shipped or candidate config reaches (restore point recorded).
3. Order the rest by that share. One unit, one PR: native code for the card, proof, then remove its wrapper and any header nothing else includes.
4. Done so far: int8 GEMM, MoE W4, hc_bf16, h256 gqa6 launch site; Glimmer global and window prefill and gqa-8 int8 prefill take the exact native form. Confirm each no longer includes a shim header before counting it.
5. GLM09's gqa-8 bf16_i8 rows are written native under this item, not through a shim.
Owner: bigcherry-2, after the KSR05 split. No new unit goes through a shim in the meantime.

## Detailed Solution & Technical Design

Per unit, choose the smallest native form in this order: (a) upstream's own unit for that card does the job: use it and delete ours; (b) the unit already has a native form selected by a launch-site option: select it and drop the header; (c) our own kernel source for the card in the component. Not an option: a new .rw layer over another card's text that still needs the imitation header.

An upstream unit of the same card included directly is not a shim. A file that only compiles for a card through substituted instructions is.

What stays default: nothing changes selection until the native row passes; the old row is removed in the same PR (no switch, no fallback). If a native form cannot match, the unit stays, is listed with the reason and goes to the owner.

### RX 6900 XT helper (gfx1030)

At aab70d7a7, libr2d-bc forces r3_compat.h into three production units. The Flash-Next helper selects the rotated E4M3 input (libr4d-bc/had_quant_act_fp8.hip), gated E4M3 output (generated fused_unit from r4d_fused_quant) and grouped W4 plus BF16 gather (generated moe_unit from r4d_moe). The owned many-row W4 source already runs directly. The same MoE unit exposes I8 for Qwen4 helper experiments. The six Flash-Next configs with gfx1030 are 2xtx-rdna2-head, 2xtx-rdna2-tail, 2xtx-rdna2-tail-combine, tp2xtx, 4gpu and 4gpu-bf16i8. Individual time shares unmeasured. nck_mx.cmake forces two more wrappers only with the experimental NCK06_LATENT_PUBLISH patch (r4d_moe_mxfp4 and r4d_nemochonk_elem_bf16). No shipped Nano helper. r2_i8_tile_test.hip is a standalone test.

Start with the independent input quantiser, then gated output, then MoE. Keep the existing row ABI and validation, replace only the measured unit in each PR and trim the boundary baseline. Use gfx1030 wave32 operations and direct packed byte arithmetic. No injected headers. Compare with the installed plugin on gpu3 alone.

```
validate BF16 operands, group and launch dimensions before writes
for each row and aligned 128 columns in a wave:
    load four BF16 values per lane
    apply the ordered Hadamard butterflies locally and across lanes
    reduce absolute maximum and store the existing scale (one for zero)
    clamp and round to nearest even E4M3, store four bytes per lane
```

Disprove first on one all-zero group and a signed impulse. Stop at any difference in output bytes, scales, rejection or launch semantics. Require exact results over serving widths and row counts including tails, then graph timings with no reproducible served shape regression. Keep the current build if either fails. Coordinate a separate serving window with the lead before promotion.

## Code Samples & Guidance

```
inventory:
  for unit in kernel components:
      hdrs  = shim headers reached by its include closure, or forced by -include
      wraps = other-card text it compiles
      if hdrs or wraps:
          reach = {(config, rank, op) : planner or recorded graph selects a row of unit}
          cost  = share of step/prefill time of those ops in a recorded profile, else unmeasured
  delete units with empty reach
  order by cost

convert(unit):
  new = first of [upstream own-card row, native launch form, own native kernel]
  records(new): no spill, private or LDS above old
  for case in shapes reached: out_new == out_old, else err(new, exact) <= err(old, exact)
  time(new) <= time(old) on every reached shape
  remove wrapper; remove header if unused; guard list (KSR06) shrinks
  compare kernel choice per rank for shipped and served configs
```

## Files

engines/radiance/shim/*, engines/radiance/components/libr3d-bc/CMakeLists.txt (wrappers: attn h256_gqa6/gqa8_bs4/geo units h128_gqa4,gqa2w,gqa4w,gqa8w,h256_gqa2/h128_gqa8/h128_gqa16/window/qsa/gqa12, quant_vit, kv_store model_bf16 and qk_norm, dense gdn s09_*, hc, ds41, collectives, fused_quant, logits_i8, moe_iqr, i8a8), libr3d-bc/native/*.rw (existing: attn h256_gqa6, gemm_8a8_prefill, gemm_i8a8, hc_bf16, moe), libr2d-bc (r3_compat.h include for had_quant, moe, fused units), libr4d-bc (r3_groups.cmake; gfx1100 and gfx1201 device passes), moe-remote (helper includes of shim)

## Validation

Per unit: byte-identical output to the shim form on the unit harness for the serving shapes (not just close), then rad-kbench --graph speed, then a card window under the lead. No auto-merge on a unit until the harness shows byte-identical.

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

## Change Log

- 2026-12-21T06:59:33.502703+00:00 (created-by): Created by bigcherry-2
- 2026-12-21T07:00:06.526486+00:00 (updated-by): Updated: section:notes
- 2026-12-21T09:07:55.164076+00:00 (updated-by): Updated: section:notes
- 2026-12-21T13:13:34.689109+00:00 (updated-by): Updated: section:notes
- 2026-12-21T13:25:37.352239+00:00 (updated-by): Updated: section:notes
- 2026-12-22T14:27:06.739168+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples
- 2026-12-22T20:42:44.228333+00:00 (updated-by): Updated: section:detailed_solution
