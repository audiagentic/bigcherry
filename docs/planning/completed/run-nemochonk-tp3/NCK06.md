---
id: NCK06
order: 0
plan: run-nemochonk-tp3
state: completed
created-at: '2026-12-20T09:25:48.718695+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P1
work: M
---

# mistrallarge5 opt-in: GDP heads, whole experts, vocabulary and token-table spans

## Description

Implement opt-in uneven TP3 for both XTX-only and three-way compute with fixed R9700 attention. Depends on NCK05 and rad0064.

## Steps

1. Replace the equal-world assumptions listed in Notes only under validated ownership. Include MTP, probe, plan keys and startup reports.
2. Implement independent GDP, dense and shared spans from design section 5. For zero shares skip kernels, weights and state while contributing zeros to the same collectives.
3. Map contiguous whole-expert windows by prefix sums over 512 for all 29 layers. Reduce the routed 768-wide partial before norm and latent out. Preserve shared math.
4. Keep token table on R9700 and vocabulary shares fixed. Test both head recipes separately.
5. Explain per-rank bytes and reconcile each discrepancy with the actual checkpoint and allocator.

## Detailed Solution & Technical Design

Use the matrix in design section 5. Start at 204/204/104 and allow 214/214/84 only after fitting. Test uniform and heat-remapped IDs for exact coverage. Keep calibration refused under uneven ownership.

## Code Samples & Guidance

XTX-only dense ffn=6144,6144,0 versus weighted ffn=4864,4864,2560. Hold lk=lv=(10,10,4) and shared rows constant first. Then vary each independently.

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

Both endpoints and the dense-only crossover explain correctly. Tests prove gap-free coverage, aligned groups, absence of empty local launches, valid collective shapes, refusal of invalid spans and unchanged TP1/2.

## Notes

2026-12-20 planned from analysis only.

2026-12-21 (v2.11.0 tag read, work S to M each): the opt-in is five plugin edits, not one. (1) world gate: mistrallarge5.cpp:632 accepts only 1, 2 or 4. (2) experts: expert_window (rad_block_latent_moe.h:380) takes an even share and refuses 512 % 3; the plugin does not read RadBuildCtx::expert_split (it does not include arch/common/rad_expert_split.h, unlike deepseek41, glm5next and ernie55), so the native expert-split named above does not exist for this plugin: add it (step 2 in rad_expert_split.h is 2). Answers the 'check first' line: 2.10.1 has no mistrallarge5 plugin at all (the plugin is new in 2.11.0). (3) sparse attention: rad_block_sdsa.h:171 and 213 require 16 % world == 0 and attn_world == world and refuse attention-zero ranks; NCK05 supplies attn_free_ok. (4) GDP: rad_block_gdp.h:191 requires n_head_all == n_head * world, and mistrallarge5.cpp:657 sets n_head = n_head_all / world: take per-rank heads from lk and lv. (5) shared expert and dense FFN shares: mistrallarge5_shard_mlp shards only when ff % world == 0 and (ff / world) % group == 0: the 4096-wide shared expert does not divide by 3 and would run replicated on every rank; the 40/40/20 row shares need the ownership path. The shared expert is separate from the dense FFN (4096 against 12288), so the shx key is needed. Latent reduce is already at the 768 latent (no change). Details: scratch note NCK01 under newmodels.

Opt-in nck06-tp3 implements per-rank GDP projections, attention omission and FFN/shared partitions. CPU recording builder exercises 72 sublayers on three ranks with draft depths 0 and 3. Pending matched build and leased parity.

The 2.12 plugin ran three ranks with and without the drafter. All 49 production patches composed and the Nano tests passed. The matched paired gate passed on this build. See docs/evidence/2026-12-22-nemochonk/README.md.

## Change Log

- 2026-12-20T09:25:48.718695+00:00 (created-by): Created by claude
- 2026-12-20T09:25:59.536958+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-20T22:08:53.001814+00:00 (updated-by): Updated: section:notes
- 2026-12-21T11:50:28.573675+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:acceptance_criteria
- 2026-12-21T13:38:53.997374+00:00 (state-transition): State: pending → in_progress

## Reviews

- RV9854
- 2026-12-21T13:40:19.409687+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-21T13:58:02.991405+00:00 (updated-by): Updated: section:notes
- 2026-12-22T07:17:30.255176+00:00 (updated-by): Updated: section:notes
- 2026-12-22T07:17:39.679621+00:00 (state-transition): State: in_progress → completed
