---
id: GLM01
order: 0
plan: run-glimmer-tp3
state: completed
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

Two facts set the capacity of every Glimmer layout and are not in the BigCherry tree today: how `museglimmer` sizes the KV cache of its 39 window layers, and whether its 1.5 vision tower can stay in host memory.

**Window cache.** One KV head costs 264 B a token a layer (i8 K and V, 128 dims each, plus scales). Two forms are possible:
- Ring: each window layer keeps 2,048 tokens. Per rank that is 13 global layers x 264 B = 3.35 KiB a token, plus a fixed 39 x 2,048 x 264 B, about 20 MiB, a session.
- Full: window layers page the whole context like global ones: 52 x 264 B = 13.41 KiB a token.

At 262K that is 13.3 against 3.4 sessions on TP3 and 8.1 against 2.1 on TP2, so GLM02's card time is planned on the answer. Read the allocator (the per-layer KV size the plugin reports to the block manager) and the block table (whether window layers free or reuse blocks behind the window). A ring that still allocates full-length block tables but frees them later counts as full for admission: record which.

**Tower.** The capacity table assumes the 3.35 GiB tower in host RAM. Read whether `museglimmer` honours the tower-placement setting for 1.5 (the key name on this host's build may differ from upstream's `vision.vision_tower_placement`; record the name found) and whether #1433's video pooling runs on the tower's device or the trunk's.

The outcome is a note, not a code change. If the answer is full context, stop before GLM02's card time and put the 3.4 and 2.1 figures to the owner.

## Code Samples & Guidance

Record the answer in Notes in this form:

```text
window-cache: ring | full | ring-with-full-admission
  source: <file>:<line> in <bump candidate sha>, #1433 head <sha>
  per-rank KV bytes a token (ledger, CPU smoke): <n> (expect 3,432 ring or 13,728 full)
tower-placement: key <name>, honoured yes|no, video pooling on <device>
```

Read only. Do not patch the plugin here; a change to window paging is its own item.

## Files

Read only: the `museglimmer` plugin source in the bump candidate, #1433's diff.

## Validation

File and line references recorded in Notes; the startup ledger's per-rank KV bytes per token compared with 3.35 KiB (ring) and 13.41 KiB (full) for one KV head.

## Effort & Risk

Small. Risk: the answer is full context, which cuts long-context capacity on both layouts; raise with the owner before GLM02 card time.

## Standards

- BigCherry worktree and Planning MCP ownership rules (docs/reference/START_HERE.md): plan state changes through the planning tool only.
- Figures quoted from the design are marked modelled until a ledger line replaces them.
- No card time and no GPU lease for steps 1 and 2; step 3 runs on the CPU smoke only.

## Acceptance Criteria

The window-cache form and the tower placement are recorded in this item's Notes with the source read, and the design's capacity table is marked ring or full.

## Notes

2026-12-20 planned from analysis only; nothing measured.

2026-12-22 (AEDT) recorded from Radiance 2.11.0 source (127f1647) and the GLM06 TP3 card logs.

window-cache: ring. source: arch/museglimmer/museglimmer.cpp:167 (sliding_window, default 2048) and :258-276 (the sliding layers declare their own RAD_KV_WINDOW group with window = m.window; the 13 full layers declare RAD_KV_FULL). Admission is not full-context: the TP3 ledger reads "2111696 tokens of context, 8.1 sessions at 262144, 3.30 KiB a token at kv-cache-dtype i8" (modelled 3.35 KiB for a ring, 13.41 for full).

tower-placement: key vision-tower-placement (config models.<name>.vision-tower-placement), honoured: yes. TP3 engine log: "the encoder towers, 54 units (3.24 GiB), in the pinned host pool, read in place (--vision-tower-placement ram)" on each of the three ranks. The tower computes on the GPU and reads its weights over the link once an image. Video: the tower itself groups patch_temporal frames (rad_block_museglimmer_vision.h:276, :367), declared with the tower; upstream PR 1433's pooling is not carried (only its reply parser, rad0122).

## Change Log

- 2026-12-20T05:39:11.719816+00:00 (created-by): Created by claude
- 2026-12-20T05:50:47.151519+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:standards
- 2026-12-22T00:06:37.692332+00:00 (updated-by): Updated: section:notes
- 2026-12-22T00:07:12.385755+00:00 (state-transition): State: pending → completed
