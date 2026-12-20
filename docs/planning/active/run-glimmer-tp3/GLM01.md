---
id: GLM01
order: 0
plan: run-glimmer-tp3
state: pending
created-at: '2026-12-20T05:39:11.719816+00:00'
breadth: ''
skill: intermediate
created-by: claude
priority: P1
work: S
---

# Glimmer 1.5 window-cache size and tower placement (card-free)

## Description

Capacity at 262K is about 13.3 sessions (TP3 8/8/16) if Glimmer's 39 sliding-window layers page only their 2,048-token window, and about 3.4 if they keep the whole context; TP2 on the XTX pair has the same 4x swing (8.1 against 2.1). Find out which before any card time. Design: [docs/design/glimmer15-tp3-copied-kv-head.md](../../../design/glimmer15-tp3-copied-kv-head.md) section 4.

## Steps

1. In the RUM53 bump candidate (v2.10.1) with upstream PR #1433 applied, read how the `museglimmer` plugin sizes KV for window layers (ring of `window` tokens or full context) and how the block table pages them.
2. Read whether `museglimmer` honours `vision-tower-placement=ram` for the 1.5 vision tower and #1433's video pooling.
3. Once a GLM02 candidate builds, confirm both with `bc-serve explain` and the startup ledger on the CPU smoke.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

Read only: the `museglimmer` plugin source in the bump candidate, #1433's diff.

## Validation

File and line references recorded in Notes; the startup ledger's per-rank KV bytes per token compared with 3.35 KiB (ring) and 13.41 KiB (full) for one KV head.

## Effort & Risk

Small. Risk: the answer is full context, which cuts long-context capacity on both layouts; raise with the owner before GLM02 card time.

## Standards



## Acceptance Criteria

The window-cache form and the tower placement are recorded in this item's Notes with the source read, and the design's capacity table is marked ring or full.

## Notes

2026-12-20 planned from analysis only; nothing measured.

## Change Log

- 2026-12-20T05:39:11.719816+00:00 (created-by): Created by claude
