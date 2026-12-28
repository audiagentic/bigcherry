---
id: RUM51
order: 0
plan: patching-radiance-upstream
state: superseded
created-at: '2026-12-17T14:56:38.059447+00:00'
breadth: ''
skill: advanced
created-by: agent
work: M
priority: P1
---

# W4 row GEMV block processing: bit-preserving geometry and scheduling gains, upstream-general where possible

## Description

**Merged into [GLM11](../../active/run-glimmer-tp3/GLM11.md) on 28 December 2026.** What is left, what is known and when to resume are there. This page keeps the full design and history.

The W4 row GEMV that serves decode MoE (gate/up N1280 K2560, down N2560 K640; 1-8 live tokens, top-k 10, recorded at class capacity) already dispatches live blocks first (#3151, dead blocks cost 0-2 us per GEMV). Further gains that keep output bytes identical, found by the 2026-12-18 reviews: a tile-fast grid without per-block division, K-round specialisation derived from K and wave size, activation staging concurrent with expert lookup, separate geometry for gate/up and down, register-resident short-K down, expert-local tile interleaving where routing repeats. Gains apply to the shared kernel, so to main and to the native helper lane alike, and most are upstream-general. Closed, do not reopen without new evidence: persistent grid, per-size recorded passes, device work list, hardware stream wait, light polling front.

## Steps

- Bench harness: one command per card for gate/up and down at live 1/4/8 with output hashes against the current kernel, at the real geometry (hidden 2560, mid 640, top-k 10).
- Direct tile-fast grid; hash-equal; keep only if no row loses.
- K-round specialisation (down one round, gate/up three rounds) derived from K and wave size, not literals.
- Activation staging concurrent with expert lookup (single barrier).
- Separate gate/up and down geometry (waves per block, output columns per block); then register-resident down.
- Expert-local tile interleaving only if captured routing shows repetition.
- Each accepted change: owned-kernel PR; upstream-general ones get upstream PR text in our own words.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Output hashes equal to the current kernel at live 1/4/8 on gfx1030, gfx1100 and gfx1201 where the row exists; per-GEMV time not slower at any row count; one engine A/B window per batch of accepted changes against the newest installed release.

## Effort & Risk



## Standards



## Acceptance Criteria

Every accepted change is bit-identical and not slower on any row count or card, recorded with its per-GEMV numbers; closed ideas stay closed.

## Notes

2026-12-22 (AEDT) dropped (lead's decision). The idea list stays in this file; ENG18's queue holds one entry pointing here.

## Change Log

- 2026-12-17T14:56:38.059447+00:00 (created-by): Created by agent
- 2026-12-17T14:56:56.964530+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-22T02:20:26.566249+00:00 (updated-by): Updated: section:notes
- 2026-12-22T02:20:32.527563+00:00 (state-transition): State: pending → deprecated
- 2026-12-28T03:24:19.069746+00:00 (state-transition): State: deprecated → pending
- 2026-12-28T05:59:18.240522+00:00 (state-transition): State: pending → superseded
