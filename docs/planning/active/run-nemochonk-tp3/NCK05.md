---
id: NCK05
order: 0
plan: run-nemochonk-tp3
state: pending
created-at: '2026-12-20T09:25:26.662383+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P1
work: M
---

# Attention-free ranks: kv=0 and q=0 shares in --tp-ownership

## Description

Extend GLM03's `kvfirst` ownership so a rank may hold no attention (`kv=0`, `q=0`). With one KV head, every attention rank holds all KV, so putting all attention on the R9700 stores KV once. Target spec: `kv=0,0,1;kvfirst=0,0,0;q=0,0,16;lk=10,10,4;lv=10,10,4;ffn=4864,4864,2560;emb=0,0,262144`. Design: [docs/design/nemochonk-nano-tp3-attention-rank.md](../../../design/nemochonk-nano-tp3-attention-rank.md) section 5.

## Steps

1. New package above GLM03's, `requires` it; `plan-ids` NCK05.
2. Tests first: accepted and refused specs, and every existing 27B and Glimmer spec unchanged.
3. `geom_from`: allow `kv[r] = 0` only with `q[r] = 0`, `kvfirst` given, and `Geom::attn_free_ok` set by the plugin; at least one attention rank.
4. KV pool, paging, admission and rad0029's own split count only attention ranks; GDP state still checked on every rank.
5. Attention blocks on an attention-free rank write zeros into the reduce buffer (no weights, no KV).

## Detailed Solution & Technical Design

rad0018 refuses an empty share; GLM03 refuses a held KV copy that no query head uses. Neither allows a rank with no attention. The new rule is narrow: a zero `kv` share is legal only with a zero `q` share, only with `kvfirst`, and only for a plugin that sets `attn_free_ok`.

**Effects.** `Geom::attn_rank[r]` is false on such ranks. The KV allocator, the tier code (rad0076-rad0086) and admission skip them; their ledger line shows `kv 0`. The attention all-reduce stays M x hidden on every rank: the attention-free ranks contribute zeros, so the three-rank chain is unchanged. The startup report names the attention ranks.

**Not changed.** Specs without zeros mean what they mean today, byte for byte.

## Code Samples & Guidance

Spec cases (n_head 16, n_head_kv 1, world 3, a plugin with attn_free_ok):

```text
accept  kv=0,0,1;kvfirst=0,0,0;q=0,0,16;lk=10,10,4;lv=10,10,4;ffn=4864,4864,2560
accept  kv=1,1,1;kvfirst=0,0,0;q=6,6,4;lk=8,8,8;lv=8,8,8;ffn=...      (fallback arm, GLM03 only)
refuse  kv=0,0,1;kvfirst=0,0,0;q=4,0,12;...                           (q on a rank with no KV head)
refuse  kv=0,0,0;kvfirst=0,0,0;q=0,0,0;...                            (no attention rank)
refuse  kv=0,0,1;q=0,0,16;...                                         (zero share without kvfirst)
refuse  same spec, plugin without attn_free_ok                        (opt-in missing)
same    kv=1,1,2;ffn=6656,6656,4096;lk=6,6,4;lv=18,18,12              (27B TP3: identical Geom)
```

Geom addition (sketch):

```cpp
bool attn_rank[RAD_MAX_RANKS];  // rank holds attention and a KV pool
bool attn_free_ok;              // plugin allows attention-free ranks
```

## Files

arch/common/rad_arch.h; core KV pool and admission; tools/tests/patch.

## Validation

Patch tests for every case; patch-lint; compose check for gfx1100 and gfx1201; the 27B TP3 startup ownership report byte-identical.

## Effort & Risk

Medium, card-free. Risk: tier code assumes rank 0 holds KV; rad0018 limit N5 already forbids rank 0 as a proxy.

## Standards

- docs/reference/patches/PATCH_AUTHORING.md: anchored `patch.py`, one anchor per hunk, explicit already-applied no-op, `SUMMARY.md` metadata matching `patch.toml`, new package `state = "untested"`.
- First failing test before production code.
- Generic code never names a model; the path is reached only through `attn_free_ok`.
- Waits for GLM03; does not fork its parser.

## Acceptance Criteria

The NemoChonk spec parses for a plugin that opts in; malformed variants are refused with reasons; no existing spec changes meaning.

## Notes

2026-12-20 planned from analysis only.

## Change Log

- 2026-12-20T09:25:26.662383+00:00 (created-by): Created by claude
- 2026-12-20T09:25:37.830972+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
