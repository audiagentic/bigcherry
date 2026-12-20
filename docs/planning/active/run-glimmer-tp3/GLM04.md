---
id: GLM04
order: 0
plan: run-glimmer-tp3
state: pending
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



## Code Samples & Guidance



## Files

The `museglimmer` plugin source and blocks; the rad0019 drafter-scaling path; a patch package (or one package with GLM03 if review prefers).

## Validation

Card-free geometry dump for the Glimmer spec (each rank's head, row and vocabulary ranges and the drafter's); if the CPU smoke runs `--tp 3` on libref, greedy text equal to `--tp 1`.

## Effort & Risk

Medium, card-free. Risk: the plugin's block structure differs from the Qwen blocks the spans were written for.

## Standards



## Acceptance Criteria

The engine builds a TP3 Glimmer world from the spec; the startup report shows the copied head and each rank's shares; per-rank weights in the ledger within 2% of 11,237 / 11,237 / 9,649 MiB (tower in host RAM).

## Notes

2026-12-20 planned from analysis only. The museglimmer source was not read when planning.

## Change Log

- 2026-12-20T05:39:36.809673+00:00 (created-by): Created by claude
