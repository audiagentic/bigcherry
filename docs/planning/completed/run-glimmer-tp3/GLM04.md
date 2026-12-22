---
id: GLM04
order: 0
plan: run-glimmer-tp3
state: completed
created-at: '2026-12-20T05:39:36.809673+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P1
work: M
---

# Glimmer plugin uneven-ownership opt-in, drafter scaling and vocabulary spans

## Description

`museglimmer` does not set `Geom::tp_owned_ok`, so `geom_from` refuses any ownership spec for it. Opt it in for IQ8R and apply the spans in its attention and FFN blocks, the DFlash2 drafter and the vocabulary. Design: [docs/design/glimmer15-tp3-copied-kv-head.md](../../../design/glimmer15-tp3-copied-kv-head.md) section 4.

## Steps

1. Set `tp_owned_ok` in `museglimmer`; attention spans (Q, gate and O by the rank's query range; K and V by `own_kv_first`); FFN spans in whole 256-row blocks (#1445's block-aligned uneven split, carried if not upstream).
2. Vocabulary: explicit spans for `token_embd`, the id-to-row map and the vocabulary-weighted IQ8R head, following rad0064.
3. Drafter: when `kv_copied` is set, scale the drafter's heads from the query split (8/2, 8/2, 16/4 query/KV) and its FFN from `own_ff_split` rounded to its blocks, extending rad0019's drafter scaling.
4. Keep calibration refused under an uneven split; confirm rad0028 (rank-consistent block drafts) is in the recipe.

## Detailed Solution & Technical Design

GLM03 makes the spec legal; this item makes `museglimmer` honour it. Only `qwen35_bf16` (rad0018) and `qwen35_fp8` / `qwen35_w8a8` (rad0019) set `Geom::tp_owned_ok` today, so every spec for Glimmer is refused before any block runs.

**Attention (gated).** Per rank: Q and gate rows for the query range (rank 0 heads 0-7, rank 1 heads 8-15, rank 2 heads 16-31, 128 rows a head); K and V rows for the head at `own_kv_first[r]`; O columns for the query range. Q/K norm and RoPE are per head and unchanged. The two XTX ranks compute the same K and V for head 0; their pools hold identical copies. O's partial sums go to the existing all-reduce (M x 6,656 bf16).

**IQ8R alignment.** Check which axis IQ8R's 256-wide scale groups run on for K and V. Along the input (K = 6,656 = 26 x 256) a single 128-row head is fine. If a group spans output rows, a one-head K/V shard of 128 rows cuts a group: then K and V for the held head must load whole groups and slice after dequant, or the copied layout is refused for this container. Record the answer before writing the spans; it is the largest unknown in this item.

**FFN.** Gate, up and down by `own_ff_split` in whole 256-row blocks (7,424 / 7,424 / 5,120 = 29 / 29 / 20), #1445's block-aligned uneven split, carried here if not upstream.

**Vocabulary.** The IQ8R head is vocabulary-weighted (width classes). Follow rad0064: each rank keeps the same rows a class, padded, and only `token_embd` and the id-to-row map take an explicit span of the rank's vocabulary share.

**Drafter (DFlash2).** 32 query and 8 KV heads (GQA 4). Under rad0019 a drafter scales from `own_kv_split`, here 1/1/1, which would give each rank 8/2.67 heads. With `kv_copied` set, scale from the query split 8:8:16 instead: 8/2, 8/2, 16/4, local GQA 4 everywhere, no copies. Its FFN follows `own_ff_split` rounded to its own blocks.

**Kept as is.** Calibration stays refused under an uneven split. rad0028 (rank-consistent block drafts) must be in the recipe: gfx1100 and gfx1201 round the selector's scores differently and drafts would diverge across ranks.

**Package.** One package beside GLM03's, or merged with it if review prefers one; `requires` the GLM03 package and rad0028; `architectures` lists `museglimmer`.

## Code Samples & Guidance

Expected startup ownership report (shape, not exact text):

```text
tp-ownership kv=1,1,1;kvfirst=0,0,1;q=8,8,16;ffn=7424,7424,5120 (kv copied)
  rank 0 gfx1100  kv head 0 (copy)  q 0-7    ffn 7424  vocab ~1/3  draft q 8 kv 2
  rank 1 gfx1100  kv head 0 (copy)  q 8-15   ffn 7424  vocab ~1/3  draft q 8 kv 2
  rank 2 gfx1201  kv head 1         q 16-31  ffn 5120  vocab ~1/3  draft q 16 kv 4
```

Weights ledger targets (tower in host RAM, within 2%): 11,237 / 11,237 / 9,649 MiB.

## Files

The `museglimmer` plugin source and blocks; the rad0019 drafter-scaling path; a patch package (or one package with GLM03 if review prefers).

## Validation

Card-free geometry dump for the Glimmer spec (each rank's head, row and vocabulary ranges and the drafter's); if the CPU smoke runs `--tp 3` on libref, greedy text equal to `--tp 1`.

## Effort & Risk

Medium, card-free. Risk: the plugin's block structure differs from the Qwen blocks the spans were written for.

## Standards

- docs/reference/patches/PATCH_AUTHORING.md for the package; new package `state = "untested"` until GLM06 passes.
- Generic code never branches on a model name; the opt-in is the plugin's own `tp_owned_ok` flag.
- Card-free first: geometry dump and, where the CPU smoke runs `--tp 3` on libref, greedy text equal to `--tp 1` before any card time.
- Note in the package README that the museglimmer source was first read in this item, not at planning time.

## Acceptance Criteria

The engine builds a TP3 Glimmer world from the spec; the startup report shows the copied head and each rank's shares; per-rank weights in the ledger within 2% of 11,237 / 11,237 / 9,649 MiB (tower in host RAM).

## Notes

2026-12-20 planned from analysis only. The museglimmer source was not read when planning.

2026-12-21 (AEDT): implemented as rad0121_glm04_museglimmer_owned (experiment glm04-museglimmer, untested). IQ8R alignment answered from the container: blk.*.attn_k/attn_v are 256x6656 with u8 scales [1x256] along the input and one bf16 scale a row, so a 128-row one-head shard cuts no group. The vocabulary keeps the even split as explicit spans (no width-classed head tensors in this container). Glimmer 1.5 uses the DFlash2 drafter, whose blocks rad0019 already spans; non-DFlash2 drafters and non-IQ8R containers are refused under a split. rad0028 is in serving-core. Card-free: applies twice on the chain, the three-rank geometry and drafter split (q 8/8/16, kv 2/2/4) pass, compose-check compile passes. Not run on a card; the ledger target (within 2% of 11,237/11,237/9,649 MiB) is open.

TP2 prefill profile (window I), for the three-rank work: at 128K, global attention 34-35%, dense GEMMs 30%, all-reduce 29-30% of profiled op time; at 32K all-reduce and GEMMs 40% each. The drafter is 0.06 s at both lengths.

2026-12-21 (AEDT) status: rad0120/rad0121 run on cards (GLM06 windows G, H: 0 faults, tools, long session, media; 8-stream differences are near-ties as on TP2). Promotion PR #3298 open, auto-merge held until a card run of the shared ownership path (Qwen 27B TP3, TP2 Glimmer) on a build carrying it. Attention split (--tp-attn-split rows) option: only glm5next honours it today; not bit-identical to heads. Bound from the TP2 per-rank profiles: global attention is 11% of 32K prefill and 34% of 128K prefill, the two ranks within 2% of each other, so a row split of the same attention moves nothing on TP2; its only gain would be a faster attention kernel (the 128K rows run about 24 TFLOP/s; 1.5x would save at most about 11% at 128K, 3.5% at 32K). An exact form is possible (splitting query rows leaves each row's summation order unchanged; only a split-K merge changes it), but with one KV head every rank already holds it, so the saving is balance only. TP3 (q=8,8,16, R9700) balance is unmeasured: window P gives per-rank attention times.

2026-12-21 (AEDT) attention kernel check (source and graph selections, no card). (a) Selection: the 13 global layers run attn_prefill_h128_gqa16_i8_bc (libr3d-bc, prio 60) for q_len 9..2048 and attn_decode_h128_gqa16_i8_bc up to 8; the 39 sliding layers run attn_window_h128_gqa16_i8kv_bc (prio 50) at every q_len. Both are libr4d's own WMMA kernels (r4d_attn_paged_gqa8.hip body; prefill tile from r4d_attn_prefill_h256_gqa6.hip, f16 WMMA, tiled paged KV, online softmax), compiled through the RDNA3 shim (units/attn_h128_gqa16.hip, 'libr4d text through the shim, no rewrite'). Not scalar. (b) The shim form is the slow one: every gfx12 WMMA becomes bcg_wmma_*_gfx12 (shim/bc_gfx11_compat.h:192-210): two operand fragment conversions (4 cross-lane moves each), a gfx11 WMMA into a ZERO accumulator, an accumulator conversion (4 cross-lane moves), then a separate add into the running accumulator: about 12 cross-lane moves and an extra add per 16x16x16 WMMA, and the accumulator is not kept native (the accumulate-once fix that made the int8 GEMM fast was not applied here). A native form already exists: rad0051's bc_b16_prefill_impl.h (BC_LIBR3_NATIVE, O_R3NATIVE, r3_wmma_f16_native, native accumulator, P row rebuilt once per tile), the attn_native setting is on by default, but its launch site is wired only for the h256_gqa6 unit (native/r4d_attn_paged_h256_gqa6.hip.rw sets R3X). The h128_gqa16 launch (g8_prefill_launch<128, G8_P_OPT_128, 1> in r4d_attn_paged_gqa8.hip) passes no O_R3NATIVE, and the window row has the same form, so Glimmer's global and sliding attention take the shim path. O_F16 is set in G8_P_OPT_128, so the native f16 form's static assert holds; unknown: whether the native impl covers the i8 KV layout at head_dim 128 (the h256 Qwen rows are fp8/bf16 caches). (c) Bound: global attention is 11% of 32K prefill, 34% of 128K, sliding 5.5% at 32K; the 128K rows run about 24 TFLOP/s against an XTX fp16 matrix peak near 120. A 1.5x kernel saves up to 11% at 128K and 3.5% at 32K; 2x saves 17% and 5.5%; sliding adds 1.5-2.5% at 32K. Option (exact: same products, same order, only the layout conversion removed, so output must be bit-identical to the shim form): add a .rw launch-site block for the h128 gqa16 unit (and window unit) that sets O_R3NATIVE, build, then check on the unit harness (kbench --graph on the exact rows, 32K and 128K context, i8 KV) for speed and byte-identical output against the shim form. Status: OPEN, needs a build and a harness window; not started.

2026-12-21 (AEDT) attention path (GLM11, docs/evidence/2026-12-21-glm11-exact-native-attention). Global int8 prefill, q2048/ctx131072: shim 76.8 ms; plain native 28.8 ms (12.8% of output elements differ, NOT taken); exact native 35.4 ms (byte-identical, taken). TP2 serving: greedy output identical, 32K prefill 1518 -> 1615 tok/s, 128K 1353 -> 1733, 260K session 298.8 -> 216.7 s. Window row stays on the shim; the prefill kernel with a window floor is about 2.4x faster but cannot be exact (27% differ), rejected.

2026-12-22 (AEDT) checked against the kept GLM06 window logs; left open.
Met: the TP3 world builds from the spec (starts in 30 s, 8.06 sessions at 262144).
Not met: per-rank weights are 10,851 / 10,851 / 9,431 MiB (engine log "own split: weights pool"; tower in host RAM) against the modelled 11,237 / 11,237 / 9,649 MiB: 3.4 / 3.4 / 2.3 % below, outside 2 %. Missing: an accepted target (the modelled figure was never measured; using less memory than modelled is not by itself a fault).
Also: the startup output shows the configured spec, not a per-rank line of heads and FFN rows, so "the startup report shows the copied head and each rank's shares" rests on the geometry test (test_glm04_museglimmer_owned.py), not on the report.

2026-12-22 (AEDT) lead decision: accept the measured weights as the target (below the model does no harm). Completed.
Accounting for the 386 / 386 / 218 MiB: NOT fully accounted. The design table's split has a third of the vocabulary rows on each rank (design section 2; about 855 MiB of token table a rank), while the engine pins the whole token table in host memory: "placement: 'token_embd.weight' (856.38 MiB) in the pinned host pool, read in place (--embedding-placement ram, the default)" (852.31 MiB on rank 2), and the towers there too: "the encoder towers, 54 units (3.24 GiB), in the pinned host pool"; together "the host pool holds the 4.07 GiB the placement flags put there". The table alone is more than the gap, so other VRAM weights are about 470 MiB (XTX) and 634 MiB (R9700) above what the model counted; the model's per-tensor breakdown was not kept, so that part cannot be split. Measured: "own split: weights pool 10851 / 10851 / 9431 MiB".
Startup report: it shows the configured spec (kv=1,1,1;kvfirst=0,0,1;q=8,8,16;ffn=7424,7424,5120), which states the copied head and the shares; there is no separate per-rank line (geometry checked by test_glm04_museglimmer_owned.py).

## Change Log

- 2026-12-20T05:39:36.809673+00:00 (created-by): Created by claude
- 2026-12-20T05:51:12.291923+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:standards
- 2026-12-21T02:26:28.746668+00:00 (updated-by): Updated: section:notes
- 2026-12-21T02:26:33.990332+00:00 (state-transition): State: pending → in_progress
- 2026-12-21T06:46:43.514596+00:00 (updated-by): Updated: section:notes
- 2026-12-21T06:57:44.558347+00:00 (updated-by): Updated: section:notes
- 2026-12-21T09:28:11.604346+00:00 (updated-by): Updated: section:notes
- 2026-12-22T00:06:49.525269+00:00 (updated-by): Updated: section:notes
- 2026-12-22T00:35:53.674743+00:00 (updated-by): Updated: section:notes
- 2026-12-22T00:35:59.215483+00:00 (state-transition): State: in_progress → completed
