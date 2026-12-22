---
id: GLM03
order: 0
plan: run-glimmer-tp3
state: completed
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

1. New patch package at the next free order (above rad0111 today); `requires` rad0018 and rad0019; `plan-ids` GLM03; backend agnostic; architecture common.
2. Parser: accept `kvfirst` in core config, help and explain; add the Glimmer spec as a `config_test` value.
3. `geom_from` in `arch/common/rad_arch.h`: refuse with a reason when `kvfirst` length differs from the world, when `kvfirst[r] + kv[r] > n_head_kv`, when a model KV head is held by no rank, when `kvfirst` is given without `q`, when a rank's query range lies outside its KV heads' groups or leaves a held head idle, or when query ranges overlap. Add `own_kv_first[]` and `kv_copied` to `Geom`; blocks take a rank's KV head from `own_kv_first`.
4. If upstream #1445 (KV-head replication span) is in the bump candidate, set its per-rank KV index from `kvfirst`; otherwise carry the span here and record the overlap for archive when #1445 lands.
5. Optional `emb` key for `token_embd`'s vocabulary span (used by GLM08), here only if it is a few lines.

## Detailed Solution & Technical Design

rad0018's `--tp-ownership` derives each rank's first KV head as the prefix sum of `kv`, and requires each rank's query heads to be whole groups of its own KV heads. With 2 KV heads and three ranks that leaves no valid uneven spec. `kvfirst` names each rank's first KV head explicitly, so two ranks may hold the same head and split its query group.

**Grammar** (only `kvfirst` is new):

```
kv=<n,..>;ffn=<n,..>[;q=<n,..>][;kvfirst=<n,..>][;lk=<n,..>;lv=<n,..>][;emb=<n,..>]
```

**Checks in `geom_from`**, each refused with a reason naming the rule:
1. `kvfirst` has one entry a rank and `kvfirst[r] + kv[r] <= n_head_kv`.
2. Every model KV head is held by at least one rank. With `kvfirst`, `kv` may sum above `n_head_kv`; without it, it still sums exactly.
3. `q` is required with `kvfirst` and sums to `n_head`.
4. Query ranges are prefix sums of `q`; rank r's range lies inside `[kvfirst[r] x G, (kvfirst[r] + kv[r]) x G)` with G = `n_head / n_head_kv`, and touches every KV head the rank holds (no idle copy).
5. Ranks sharing a head split its group into disjoint ranges; all query heads are covered once.

**Geom.** Add `own_kv_first[]` (per rank) and `kv_copied` (true when any head is held twice). Without `kvfirst`, `own_kv_first` is filled from the prefix sum so existing blocks read the same values as today. Blocks take the rank's KV rows from `own_kv_first` instead of recomputing the prefix sum.

**Upstream #1445.** It adds a KV-replication span for `world > n_head_kv` with even shares. If it is in the RUM53 candidate, set its per-rank KV index from `own_kv_first` and keep only the checks; if not, carry the span here and note the overlap so the package is reduced when #1445 lands.

**`emb`** (optional, for GLM08): `token_embd`'s vocabulary span apart from the head's; ranks with no rows add zeros to the embedding all-reduce; refused for a tied head. Include it only if it stays a few lines; otherwise leave it to GLM08.

**Package.** Next free order (above rad0111 today), `kind = "enhancement"`, `origin = "local"`, `backend = "agnostic"`, `requires` rad0018 and rad0019, `plan-ids = ["GLM03"]`, `tags = ["tensor-parallel"]`.

## Code Samples & Guidance

Accepted and refused specs for the patch tests (n_head 32, n_head_kv 2, world 3):

```text
accept  kv=1,1,1;kvfirst=0,0,1;q=8,8,16;ffn=7424,7424,5120
accept  kv=1,1,1;kvfirst=0,1,1;q=16,8,8;ffn=...          (copy on ranks 1 and 2)
refuse  kv=1,1,1;kvfirst=0,0,1;ffn=...                   (q missing with kvfirst)
refuse  kv=1,1,1;kvfirst=0,0,0;q=8,8,16;ffn=...          (KV head 1 held by no rank)
refuse  kv=1,1,1;kvfirst=0,0,2;q=8,8,16;ffn=...          (kvfirst + kv > n_head_kv)
refuse  kv=1,1,1;kvfirst=0,0,1;q=8,10,14;ffn=...         (rank 1's range crosses into head 1's group)
refuse  kv=1,1,1;kvfirst=0,0,1;q=16,0,16;ffn=...         (rank 1 holds a copy it never uses)
refuse  kv=1,1;kvfirst=0,0,1;q=8,8,16;ffn=...            (kvfirst length differs from kv)
same    kv=1,1,2;ffn=6656,6656,4096;lk=6,6,4;lv=18,18,12 (27B TP3: identical Geom to today)
```

Geom addition (sketch):

```cpp
int  own_kv_first[RAD_MAX_RANKS];  // first KV head held by each rank
bool kv_copied;                    // any KV head held by more than one rank
```

## Files

`arch/common/rad_arch.h`; core config/help/explain; `rad_block_attn_gated.h` and `rad_block_attn_gated_q.h`; tests under `tools/tests/patch`.

## Validation

Patch tests for every accepted and refused spec, including today's 27B specs (must split exactly as before); patch-lint; compose check for gfx1100 and gfx1201; the 27B TP3 startup ownership report unchanged.

## Effort & Risk

Medium, card-free. Risk: #1445's span shape differs from what this item assumes; reconcile at the bump.

## Standards

- docs/reference/patches/PATCH_AUTHORING.md: anchored `patch.py`, one anchor per hunk, explicit already-applied no-op, `applies_if` only for a genuine alternate upstream shape, `SUMMARY.md` metadata matching `patch.toml`, new package `state = "untested"`.
- First failing test before production code: add the refused and accepted specs to `tools/tests/patch` before the parser change.
- No change of meaning for any shipped spec; the 27B TP3 startup ownership report must be byte-identical.
- Generic code never names a model; the copied-head path is reached only through `kvfirst` and `tp_owned_ok`.

## Acceptance Criteria

The Glimmer spec parses for a two-KV-head model; every malformed variant is refused with its reason; no existing spec changes meaning.

## Notes

2026-12-20 planned from analysis only.

2026-12-21 (AEDT) implemented as rad0120_glm03_kvfirst (state untested, experiment glm03-kvfirst, not in serving-core). Upstream #1445 and #1433 are not in v2.11.0: both were closed on 2026-12-20 as being merged by hand, no tag yet. This patch does not need #1445's span (the ownership path computes each rank's KV offset itself); the next bump must be checked for overlap in museglimmer. Card-free done: specs through the patched geometry (Glimmer spec, a spec without kvfirst unchanged, each malformed variant refused with its reason), host syntax check of config.cpp, config_test.cpp and the bf16/fp8 Qwen plugins, patch-lint. A head held by no rank is refused by the per-rank range check (it cannot pass it), so it has no message of its own. A DFlash2 drafter under a copied head is refused until GLM04. The optional emb key is not included. Not done: the 27B TP3 startup ownership report on cards.

2026-12-22 (AEDT) closing evidence.
- Specs: tools/tests/patch/test_glm03_kvfirst.py passed against the pinned source (the Glimmer spec splits q 8/8/16 with KV head 0 copied; a kv=1,1,2 spec without kvfirst splits as before; 13 malformed specs refused, each with its reason). A KV head held by no rank is refused by the per-rank range check ("lie outside"). patch-lint exits 0.
- Compile on gfx1100 and gfx1201: rad0120 is in serving-core, was built and served on both (patch evidence, mechanics) and is in the released 2.11.0 line that passes Gate E.
- 27B TP3 ownership unchanged: Gate E engine logs before the patch (archives 96244c4a, 9261b61d) and on release 2110.11.0 (79ce8c48) have the same lines: "--tp-ownership kv=1,1,2;ffn=6656,6656,4096;lk=6,6,4;lv=18,18,12", "kv capacity: 110528 tokens in all, 13.49 sessions", and ranks loading 10.58 / 10.58 / 7.89 GiB.

## Change Log

- 2026-12-20T05:39:28.465522+00:00 (created-by): Created by claude
- 2026-12-20T05:51:03.991803+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:standards, section:steps
- 2026-12-21T01:15:23.867906+00:00 (updated-by): Updated: section:notes
- 2026-12-22T00:06:43.331830+00:00 (updated-by): Updated: section:notes
- 2026-12-22T00:07:18.795053+00:00 (state-transition): State: pending → completed
