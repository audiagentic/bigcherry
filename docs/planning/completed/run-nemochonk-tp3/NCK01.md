---
id: NCK01
order: 0
plan: run-nemochonk-tp3
state: completed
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

1. Reconcile the tag findings in Notes with the composed candidate. Verify ABI, gather bounds and tests directly where PR provenance is missing.
2. Cite TP2 replication, GDP and conv state, shared width, latent reduction and even expert windows. Trace host misses.
3. Check BF16 and FP8 selection, indexer and MTP metadata, group allocation and actual row strides. Compare the local IQ8R manifest and head with the conversion target.
4. Confirm gfx1100 coverage for both dense splits and inventory gfx1030 latent helper gaps for NCK10. Record evidence in design section 10.

## Detailed Solution & Technical Design

Publish the tag evidence summarized in Notes with source locations, including limits of the snapshot history. Verify the composed 2.11.0 pin against these findings. Carry remaining hardware questions into NCK02–04 and NCK10.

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

2026-12-21 verified v2.11.0 127f1647 source and IQ8R metadata. Design section 10 records the findings, host miss path, activation scale and GDP alignment constraints. NCK03 device qualification remains open.

## Change Log

- 2026-12-20T09:23:56.515671+00:00 (created-by): Created by claude
- 2026-12-20T09:24:07.513867+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-20T22:09:10.544165+00:00 (updated-by): Updated: section:notes
- 2026-12-21T11:49:39.335593+00:00 (updated-by): Updated: section:steps
- 2026-12-21T11:51:27.923054+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-21T12:09:16.671941+00:00 (state-transition): State: pending → in_progress
- 2026-12-21T12:14:42.415773+00:00 (updated-by): Updated: section:notes
- 2026-12-21T12:14:50.634841+00:00 (state-transition): State: in_progress → completed
