---
id: NCK09
order: 0
plan: run-nemochonk-tp3
state: pending
created-at: '2026-12-20T09:26:55.963830+00:00'
breadth: ''
skill: intermediate
created-by: claude
priority: P3
work: M
---

# Optional: copied-KV fallback arm, vision tower on a card, fp8_ds KV

## Description

Follow-ups kept only if they help: the fallback arm with the KV head copied on every rank (GLM03 alone, q 6/6/4, needs gfx1100 sparse attention and FP8 indexer rows), the vision tower on the R9700 instead of host RAM, and fp8_ds KV against i8 if upstream wires it. Design: [docs/design/nemochonk-nano-tp3-attention-rank.md](../../../design/nemochonk-nano-tp3-attention-rank.md) sections 5, 7 and 10.

## Steps

1. Fallback arm only if a gfx1100 sparse-attention port lands upstream: modelled 4.3 sessions at 262K and 16.6 ms; A/B against the design.
2. Vision tower: measure image TTFT with the tower in host RAM; try the tower on the R9700 at the cost of about 3 GiB of KV (about 2 sessions at 262K).
3. fp8_ds KV (528-byte row) against i8 at equal size on the TP1 reference, if upstream selects it.

## Detailed Solution & Technical Design

None of these is on the critical path. The fallback arm exists to show the design's KV claim on real cards: three copies of the single KV head leave about 6.1 GiB a rank against 19.4 GiB once. The tower on the R9700 trades KV for image first-token time; a single-rank tower mode would be needed for any other card.

## Code Samples & Guidance

Fallback spec: `kv=1,1,1;kvfirst=0,0,0;q=6,6,4;lk=8,8,8;lv=8,8,8;ffn=...` with `expert-split 150,150,212` (modelled balance of free memory).

## Files

engines/radiance/configs (arms only); docs/evidence/<date>-nck09-*/.

## Validation

Each arm measured against the design on the same build, or recorded as not run with the reason.

## Effort & Risk

Medium; depends on upstream work for two of the three arms.

## Standards

- Card time only under the exclusive GPU lease; evidence under `docs/evidence/` with build id and activation marker.
- Modelled figures in this item are replaced, not averaged, by measured ones; any figure not measured stays marked as modelled.

## Acceptance Criteria

Each arm kept only if it helps with no step-time cost, or closed with its reason.

## Notes

2026-12-20 planned from analysis only.

## Change Log

- 2026-12-20T09:26:55.963830+00:00 (created-by): Created by claude
- 2026-12-20T09:27:07.303277+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
