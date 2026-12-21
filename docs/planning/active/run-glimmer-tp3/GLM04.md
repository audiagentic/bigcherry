---
id: GLM04
order: 0
plan: run-glimmer-tp3
state: in_progress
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

## Change Log

- 2026-12-20T05:39:36.809673+00:00 (created-by): Created by claude
- 2026-12-20T05:51:12.291923+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:standards
- 2026-12-21T02:26:28.746668+00:00 (updated-by): Updated: section:notes
- 2026-12-21T02:26:33.990332+00:00 (state-transition): State: pending → in_progress
- 2026-12-21T06:46:43.514596+00:00 (updated-by): Updated: section:notes
