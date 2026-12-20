---
id: NCK01
order: 0
plan: run-nemochonk-tp3
state: pending
created-at: '2026-12-20T09:23:56.515671+00:00'
breadth: ''
skill: intermediate
created-by: claude
priority: P1
work: S
---

# Read upstream mistrallarge5 at v2.11.0: TP split, state sizes, gfx1100 rows

## Description

Card-free source read that settles the design's open inputs before any code: how upstream's TP2 splits the sparse-MQA heads, the single KV head, the lightning indexer, GDP heads, the shared expert and the routed experts; the GDP state dtype and size; the shared-expert width; the KV row layout; which mistrallarge5 rows exist for gfx1100 in the tag; and how `expert_tiered` serves a non-resident expert (host streaming or CPU tail). Design: [docs/design/nemochonk-nano-tp3-attention-rank.md](../../../design/nemochonk-nano-tp3-attention-rank.md) sections 2, 6 and 10.

## Steps

1. Fetch the v2.11.0 tag source (no pin change) and confirm the `mistrallarge5` plugin, #1357 and the plugin ABI (52) are in it.
2. Read the plugin's `Geom` and block code for TP2: per-rank spans for Q/K/V/O, indexer `wq_b`/`wkw`, GDP rows and state, latent in/out, shared expert, routed experts, vocabulary.
3. Record GDP state dtype and bytes per session, conv state, shared-expert width, KV row bytes (bf16 and the unused fp8_ds row).
4. List every kernel the plugin selects and whether a gfx1100 (libr3d) row exists; note the local-shape limits (GDP heads, MQA heads, GEMM N/K).
5. Read the expert_tiered host path: what a route to a non-resident expert costs and whether a whole-expert `expert-split` is accepted for this plugin.
6. Update the design's open items through a docs PR.

## Detailed Solution & Technical Design

The design's memory and kernel tables rest on five unread facts. Each is answered from the tag source, file and line, not from the PR thread:

| question | design assumption | why it matters |
|---|---|---|
| TP2 indexer split | replicated on each attention rank | TP3 runs it on the R9700 alone; if TP2 splits heads, long-context TTFT may double |
| KV head at TP2 | replicated | confirms the per-rank KV cost |
| GDP state | fp32, 32 x 24 x 128 x 64 (about 25 MiB a session) | GDP reserve on every rank |
| Shared-expert width | separate from the dense FFN | whether a `shx` ownership key is needed |
| Latent MoE reduce | after latent out, M x 3,072 | whether the FFN reduce can move to the 768 latent |

Also record whether the gfx1100 community port (around #1426) is in the tag, and whether upstream 2.10.1's derived whole-expert ownership covers mistrallarge5 (the native `expert-split`).

## Code Samples & Guidance

Findings table to add to the design's section 10:

```text
fact                     value        source (file:line at v2.11.0)
indexer at TP2           ...          arch/mistrallarge5/...
kv head at TP2           ...
gdp state                dtype, bytes/session
shared expert width      ...
latent reduce point      ...
gfx1100 rows present     list
expert_tiered miss path  stream | cpu tail
```

## Files

docs/design/nemochonk-nano-tp3-attention-rank.md (findings only).

## Validation

Each row of the findings table names a file and line in the v2.11.0 tag.

## Effort & Risk

Small, card-free. Risk: the tag differs from #1394's last branch state; read the tag, not the PR.

## Standards

- Facts from the tag source only; PR comments are leads, not evidence.
- The 2.11.0 bump is owned by patching-radiance-upstream (after RUM53); this item does not change the pin.
- No code or config change in this item.

## Acceptance Criteria

The five design assumptions are confirmed or corrected in the design with sources, and the NCK03 row list is fixed.

## Notes

2026-12-20 planned from analysis only.

2026-12-21 read from the v2.11.0 tag (scratch note NCK01 under newmodels; the design's section 10 still to be updated by a docs PR): indexer and the one KV head are replicated at TP2 (rad_block_sdsa.h:40-43); GDP state fp32, 768 KiB a layer a sequence plus conv 99 KiB, 27.1 MiB a session over 32 layers; shared expert 4096 wide, separate from the 12288 dense FFN; latent all-reduce at the 768 latent before the norm; kv-cache-dtype bf16 or fp8 only; the plugin is new in 2.11.0; plugin ABI 52; TP3 is refused in four places (NCK06 notes); gfx1100 rows missing for wres, gdp and relu2_clamped (NCK03 notes). PR 1357 cannot be proven from the mirror (one snapshot commit a release, no PR metadata); the draft head's gather buffer is declared world * kDraftTopR wide (mistrallarge5.cpp:567), consistent with the fix, and tests/mistrallarge5_test.cpp runs worlds 1, 2 and 4.

## Change Log

- 2026-12-20T09:23:56.515671+00:00 (created-by): Created by claude
- 2026-12-20T09:24:07.513867+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-20T22:09:10.544165+00:00 (updated-by): Updated: section:notes
