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

### First unit: int8 GEMM on gfx1100, IQ8R up to 64 rows (revised 2026-12-23 after measuring option (a))

Option (a), upstream's own gfx11 rows, is rejected by measurement. One XTX, 25 served IQ8R shapes, bytes at every M from 1 to 64, time in three alternating rounds (spread 0.5 to 1.7 %): error against the exact product is the same for all three kernels (no case larger than ours; bytes differ in f32 rounding only). Time, sum over shapes, against libr3d-bc:

| M | 1 | 4 | 8 | 16 | 32 | 48 | 64 |
|---|---|---|---|---|---|---|---|
| libr3d gemm_nt_q_iq8r_halo_m16 | -1% | 0% | +5% | +4% | +49% | +48% | +113% |
| libr3d gemm_nt_q_iq8r_halo_tiled | +2% | +4% | +12% | +8% | +63% | +62% | +131% |
| better of the two per shape | -1% | 0% | +4% | +3% | +49% | +48% | +113% |

Option (b) does not exist (the unit has no launch-site native option). So (c): our own gfx11 kernel source in libr3d-bc, written for gfx11 operand and accumulator layouts, covering M <= 64 (M 8 and 16, decode, are slower upstream on individual shapes by up to 45 %). Not a .rw layer over the gfx12 text and not a copy of it (library rules 2 and 3).

```
row gemm_iq8r_nt_m16_bc (M <= 64, K % 256, N % 16):      # same name, priority, constraints and weight layout as today
  grid: tiles of 16 output rows x 16 weight rows; K split across waves in 256-wide scale groups
        split and waves per group: taken from the current kernel's measured records, per M tile count (no new tuning constants)
  wave32, per (m tile, n tile, K part):
    for each 256-group in part:
      for each of 16 K-steps: A = load 16 bytes x 16 rows, B = load 16 bytes x 16 weight rows   # gfx11 rows, no lane exchange
                              acc_i32 = wmma_i32_16x16x16_iu8(A, B, acc_i32)                    # gfx11 layout throughout
      C_part += float(acc_i32[slot]) * sA[m(slot)] * sB[n(slot)]                                # indexed by the gfx11 slot
    reduce K parts through LDS, write bf16
  M <= 4: the vector form (dot products), as today's row selects it
failure: a shape outside the constraints is declined, upstream's row takes it
```

Order: the M 33..64 tiles first (largest gain over upstream), then 17..32, then <= 16 and the vector form. The row keeps the current kernel for a tile count until the new form passes there; the shim include is removed when the last one has. Group 128 (i8a8 rows: Qwen4, Flash-Next) and the tiled and multi rows are the same design and follow as their own steps, each with its own upstream measurement first.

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

First unit (int8 GEMM, IQ8R). Smallest disproving test: the M 49..64 form alone on one XTX at the 25 served shapes: error against the exact product no larger than the current kernel's in any case, time not above it beyond the repeat spread, records without spill. Stop rule: a larger error is a layout bug and stops the step; a form that stays slower after its grid matches the current one is recorded here and the unit is listed for the owner, not shipped. Card-free: the unit builds with no shim include and no bcg_ symbol.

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

2026-12-23: native gfx11 IQ8R kernel for 33-64 rows measured (docs/evidence/2026-12-23-glm11-iq8r-native/; code on branch node/glm11-iq8r-native, not merged). Bytes identical at 800 points, totals faster per M, but served shapes remain slower: 256x5120 M 48 by 53 % (outlier), large shapes at M 40/48 by 2-9 %, M 49-64 by up to 1.9 %. Same kernel form, K split and wave count as today's. Open; 17-32 rows not written. Next unit taken meanwhile: Glimmer h128 attention.

2026-12-23: load-order variants of the native IQ8R kernel measured (same evidence folder, timing-load-order.csv). Requesting the next tile's activation only after the current tile's matrix steps removes the 256x5120 / 512x5120 M 48 outlier (+50 % to +3..5 %) but costs up to 7 % on large shapes; 8192x5120 M 48 stays +15 % in every variant. None passes; today's row stays; IQ8R 33-64 open.

2026-12-23 queued option for IQ8R 33-64 (lead, not dropped): the two load orders each win on different shapes, so the row could pick the instantiation by shape at launch; the choice must follow from a stated rule (e.g. waves per SIMD), not a table of shapes. That leaves 8192x5120 M 48 (+15 % in every variant) to explain; codex-nck13 may take it.

2026-12-23 h128, option (a) measured on the unit harness (one 7900 XTX, 3 alternating runs): upstream libr3d's own attn_prefill_h128_gqa16_i8, attn_decode_h128_gqa16_i8 and attn_decode_h128_gqa8w_i8 are faster than our _bc rows in all 24 cases (decode 5-43 %, prefill 17-71 %). Bytes differ. Relative L2 error against the exact reference is level within 0.3 % except long-context prefill (q1373/ctx32768 +2.5 %, q2048/ctx131072 +3.7 %) and one max error (q2048/ctx32768 1.26e-4 to 1.48e-4). Rule 9 (error no larger) is not met as written; decision with the lead and owner. Not yet covered: chained forms, window, qrow, gqa8, prefill gqa8w, serving.

2026-12-23 h128 int8 prefill error: cause is O_FOLDQ (softmax scale folded into the query) in upstream's gqa16 prefill; with that option off the error is at or below ours in all eight harness cases at upstream's speed (evidence: docs/evidence/2026-12-23-glm11-h128-upstream, prefill-options.csv). Fix form: a thin libr3d-bc launcher that includes upstream's source and launches without O_FOLDQ (no copy), for int8-KV layouts and TP3's XTX ranks; decode not yet checked. 2026-12-23 shipped TP2 16/8 rows, kernels actually launched: prefill runs the exact native form; window runs r4d_win kernels; decode runs the native form only at one wave, its 4- and 8-wave kernels carry no native option (shim form). The remaining native work for bf16_i8 h128 is therefore the split-KV decode, not new prefill kernels.

## Change Log

- 2026-12-21T06:59:33.502703+00:00 (created-by): Created by bigcherry-2
- 2026-12-21T07:00:06.526486+00:00 (updated-by): Updated: section:notes
- 2026-12-21T09:07:55.164076+00:00 (updated-by): Updated: section:notes
- 2026-12-21T13:13:34.689109+00:00 (updated-by): Updated: section:notes
- 2026-12-21T13:25:37.352239+00:00 (updated-by): Updated: section:notes
- 2026-12-22T14:27:06.739168+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples

- 2026-12-22T14:29:30.878913+00:00 (updated-by): Updated: section:detailed_solution, section:validation, section:notes
- 2026-12-22T20:00:34.734177+00:00 (updated-by): Updated: section:notes
- 2026-12-22T21:26:04.915936+00:00 (updated-by): Updated: section:notes
- 2026-12-22T21:26:26.954644+00:00 (updated-by): Updated: section:notes
- 2026-12-22T21:35:14.928466+00:00 (updated-by): Updated: section:notes
- 2026-12-22T21:55:04.037226+00:00 (updated-by): Updated: section:notes
