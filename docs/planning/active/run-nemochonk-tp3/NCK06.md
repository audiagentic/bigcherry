---
id: NCK06
order: 0
plan: run-nemochonk-tp3
state: pending
created-at: '2026-12-20T09:25:48.718695+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P1
work: M
---

# mistrallarge5 opt-in: GDP heads, whole experts, vocabulary and token-table spans

## Description

Opt the mistrallarge5 plugin into uneven ownership (`tp_owned_ok`, `attn_free_ok`) for its IQ8R path: GDP rows by `lk`/`lv`, dense FFN and shared expert by row shares, routed experts by the native whole-expert `expert-split` (215,215,82), head vocabulary-weighted per rad0064 and the token table whole on the R9700. Design: [docs/design/nemochonk-nano-tp3-attention-rank.md](../../../design/nemochonk-nano-tp3-attention-rank.md) sections 3 and 6.

## Steps

1. Patch package requiring NCK05 and rad0064; `plan-ids` NCK06.
2. GDP: `bc_own_linear_heads` with 24/24 heads; spans for `gdp_in` (q, k, v, gate, beta, decay rows), conv weights and state, `gdp_out` columns.
3. Dense FFN and shared expert by whole 256-row blocks (`shx` key only if NCK01 shows a different width).
4. Routed experts: accept the native `expert-split` with uneven counts; router and `latent_in` replicated; latent out per rank before the FFN reduce.
5. Vocabulary spans: head weighted 40/40/20; token table via GLM03's `emb`; MTP head and `eh_proj` follow.
6. Startup report per rank: weights within 2% of 21,976 / 21,976 / 10,515 MiB (modelled).

## Detailed Solution & Technical Design

**Split at the design point.**

| part | XTX0 | XTX1 | R9700 |
|---|---|---|---|
| GDP QK/V heads | 10 | 10 | 4 |
| dense FFN rows | 4,864 | 4,864 | 2,560 |
| routed experts a layer | 215 | 215 | 82 |
| head vocabulary | 40% | 40% | 20% |
| token table | none | none | whole |
| attention, indexer, MTP attention | none | none | all |

Expert ownership is by stored heat (the RHP heat tools), hottest experts spread so each rank's routed reads track its count; the first bring-up may use index order. MXFP4 experts are whole, so no scale group ever straddles ranks. IQ8R trunk rows split in whole 256-wide K blocks. Calibration stays refused under the uneven split, as in rad0018.

**Check first:** whether upstream's derived whole-expert ownership (2.10.1) already covers mistrallarge5; if it does, this item only accepts the uneven counts. rad0101 (Qwen4) is the precedent for the opt-in shape.

## Code Samples & Guidance

Model config outline:

```yaml
models:
  nemochonk:
    model: nemochonk-nano/rad/nemochonk-nano-iq8r-i8head.rad
    tp: 3
    tp-ownership: "kv=0,0,1;kvfirst=0,0,0;q=0,0,16;lk=10,10,4;lv=10,10,4;ffn=4864,4864,2560;emb=0,0,262144"
    expert-split: "215,215,82"
    kv-cache-dtype: i8
    vision-tower-placement: ram
```

Rank weight check:

```text
rank  expected MiB (modelled)  reported  delta
0     21,976
1     21,976
2     10,515
```

## Files

arch/mistrallarge5 (plugin opt-in via patch); engines/radiance/patches/<next>_mistrallarge5_tp_owned/; tools/tests/patch.

## Validation

Patch tests and patch-lint pass; compose check for gfx1100 and gfx1201; `bc-serve explain` on the TP3 config shows the spans and per-rank weights.

## Effort & Risk

Medium, card-free. Risk: GDP rows are head-major in the checkpoint per #1394, but the gate and beta rows may be grouped differently; NCK01 confirms.

## Standards

- docs/reference/patches/PATCH_AUTHORING.md: anchored `patch.py`, one anchor per hunk, explicit already-applied no-op, `SUMMARY.md` metadata matching `patch.toml`, new package `state = "untested"`.
- Spans only under `Geom::tp_owned`; the even TP1/TP2 paths stay byte-identical.
- Modelled figures in this item are replaced, not averaged, by measured ones; any figure not measured stays marked as modelled.

## Acceptance Criteria

The TP3 config explains with every span and the per-rank weights within 2% of the modelled split.

## Notes

2026-12-20 planned from analysis only.

2026-12-21 (v2.11.0 tag read, work S to M each): the opt-in is five plugin edits, not one. (1) world gate: mistrallarge5.cpp:632 accepts only 1, 2 or 4. (2) experts: expert_window (rad_block_latent_moe.h:380) takes an even share and refuses 512 % 3; the plugin does not read RadBuildCtx::expert_split (it does not include arch/common/rad_expert_split.h, unlike deepseek41, glm5next and ernie55), so the native expert-split named above does not exist for this plugin: add it (step 2 in rad_expert_split.h is 2). Answers the 'check first' line: 2.10.1 has no mistrallarge5 plugin at all (the plugin is new in 2.11.0). (3) sparse attention: rad_block_sdsa.h:171 and 213 require 16 % world == 0 and attn_world == world and refuse attention-zero ranks; NCK05 supplies attn_free_ok. (4) GDP: rad_block_gdp.h:191 requires n_head_all == n_head * world, and mistrallarge5.cpp:657 sets n_head = n_head_all / world: take per-rank heads from lk and lv. (5) shared expert and dense FFN shares: mistrallarge5_shard_mlp shards only when ff % world == 0 and (ff / world) % group == 0: the 4096-wide shared expert does not divide by 3 and would run replicated on every rank; the 40/40/20 row shares need the ownership path. The shared expert is separate from the dense FFN (4096 against 12288), so the shx key is needed. Latent reduce is already at the 768 latent (no change). Details: scratch note NCK01 under newmodels.

## Change Log

- 2026-12-20T09:25:48.718695+00:00 (created-by): Created by claude
- 2026-12-20T09:25:59.536958+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-20T22:08:53.001814+00:00 (updated-by): Updated: section:notes
