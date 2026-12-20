---
id: GLM03
order: 0
plan: run-glimmer-tp3
state: pending
created-at: '2026-12-20T05:39:28.465522+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P1
work: M
---

# Copied-KV-head ownership: kvfirst key for --tp-ownership

## Description

rad0018 refuses any rank whose query heads are not whole groups of its own KV heads, so Glimmer's 8/8/16 query split over two KV heads cannot be written. Add an optional `kvfirst` key so two ranks can hold the same KV head and split its query group. Target spec: `kv=1,1,1;kvfirst=0,0,1;q=8,8,16;ffn=7424,7424,5120`. Design: [docs/design/glimmer15-tp3-copied-kv-head.md](../../../design/glimmer15-tp3-copied-kv-head.md) section 3.

## Steps

1. New patch package after rad0064; `requires` rad0018 and rad0019; `plan-ids` GLM03; backend agnostic; architecture common.
2. Parser: accept `kvfirst` in core config, help and explain; add the Glimmer spec as a `config_test` value.
3. `geom_from` in `arch/common/rad_arch.h`: refuse with a reason when `kvfirst` length differs from the world, when `kvfirst[r] + kv[r] > n_head_kv`, when a model KV head is held by no rank, when `kvfirst` is given without `q`, when a rank's query range lies outside its KV heads' groups or leaves a held head idle, or when query ranges overlap. Add `own_kv_first[]` and `kv_copied` to `Geom`; blocks take a rank's KV head from `own_kv_first`.
4. If upstream #1445 (KV-head replication span) is in the bump candidate, set its per-rank KV index from `kvfirst`; otherwise carry the span here and record the overlap for archive when #1445 lands.
5. Optional `emb` key for `token_embd`'s vocabulary span (used by GLM08), here only if it is a few lines.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

`arch/common/rad_arch.h`; core config/help/explain; `rad_block_attn_gated.h` and `rad_block_attn_gated_q.h`; tests under `tools/tests/patch`.

## Validation

Patch tests for every accepted and refused spec, including today's 27B specs (must split exactly as before); patch-lint; compose check for gfx1100 and gfx1201; the 27B TP3 startup ownership report unchanged.

## Effort & Risk

Medium, card-free. Risk: #1445's span shape differs from what this item assumes; reconcile at the bump.

## Standards



## Acceptance Criteria

The Glimmer spec parses for a two-KV-head model; every malformed variant is refused with its reason; no existing spec changes meaning.

## Notes

2026-12-20 planned from analysis only.

## Change Log

- 2026-12-20T05:39:28.465522+00:00 (created-by): Created by claude
