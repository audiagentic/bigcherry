---
id: ENG12
order: 0
plan: tuning-radiance-engine
state: pending
created-at: '2026-12-08T11:38:15.960050+00:00'
breadth: ''
skill: basic
created-by: agent
---

# Qwen4 DFlash2: native tree verification

## Description

Coordinate existing QFP43 selector work without duplicating Flash-Next. GPU comparison depends ENG11; card-free work independent.

## Steps

Audit pinned arch/common/rad_block_dflash2.h, gen_dflash_tree_bf16.hip and Qwen3.5 hybrid tree path. Wire Qwen4 tree parents/masks, rank-consistent topology, GDN, convolution, KV, HC and remote experts. Default off; reject unsupported explicit tree requests.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Card-free declaration tests, independent linear-prefix oracle for per-node logits and committed state, branch divergence, cancellation, mixed batches and rank agreement.

## Effort & Risk



## Standards



## Acceptance Criteria

Only accepted path commits; rejected branches never contaminate next step. Match numerical gates and independent linear outputs; document supported modes.

## Notes

Programme: ENG11–ENG17 / RSC37. Prerequisites: card-free work independent; ENG11 required for matched hardware comparisons. Unblocks ENG13, ENG14 integration, ENG16 and RSC37. Coordinate QFP43; reuse shared tree implementation.

## Change Log

- 2026-12-08T11:38:15.960050+00:00 (created-by): Created by agent
- 2026-12-08T11:44:41.517540+00:00 (updated-by): Updated: section:notes
