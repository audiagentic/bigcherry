---
id: NCK09
order: 0
plan: run-nemochonk-tp3
state: completed
created-at: '2026-12-20T09:26:55.963830+00:00'
breadth: ''
skill: intermediate
created-by: claude
priority: P3
work: M
---

# Optional copied-KV and vision placement controls

## Description

After NCK08 evaluate copied KV if gfx1100 attention becomes available and test vision tower placement. Cache qualification belongs to NCK04.

## Steps

1. Compare replicated KV with the single pool if supported, including memory, TTFT and throughput.
2. Compare RAM and R9700 tower placement for image TTFT and lost session capacity.

## Detailed Solution & Technical Design

None of these is on the critical path. The fallback arm exists to show the design's KV claim on real cards: three copies of the single KV head leave about 6.1 GiB a rank against 19.4 GiB once. The tower on the R9700 trades KV for image first-token time; a single-rank tower mode would be needed for any other card.

## Code Samples & Guidance

Fallback spec: `kv=1,1,1;kvfirst=0,0,0;q=6,6,4;lk=8,8,8;lv=8,8,8;ffn=...` with `expert-split 150,150,212` (modelled balance of free memory).

## Files

engines/radiance/configs (arms only); docs/evidence/<date>-nck09-*/.

## Validation

Each arm measured against the design on the same build, or recorded as not run with the reason.

## Effort & Risk

Medium. Copied KV needs gfx1100 sparse attention and indexer support.

## Standards

- Card time only under the exclusive GPU lease; evidence under `docs/evidence/` with build id and activation marker.
- Modelled figures in this item are replaced, not averaged, by measured ones; any figure not measured stays marked as modelled.

## Acceptance Criteria

Each arm kept only if it helps with no step-time cost, or closed with its reason.

## Notes

2026-12-20 planned from analysis only.

NCK06 explicitly requires all 16 sparse attention heads on rank 2. Copied KV cannot be exercised until gfx1100 supports this attention path. Managed resq-ab confirmed 3.11 GiB of encoder weights per rank in RAM. The pin offers a common tower placement, with no R9700-only selector. Leave both optional arms out of the text capacity comparison. No image TTFT or copied-KV result claimed.

Close without a separate vision profile. RAM placement is active and each XTX is attention-free. Reopen for a supported gfx1100 sparse attention implementation or measured vision demand. See docs/evidence/2026-12-22-nemochonk/README.md.

## Change Log

- 2026-12-20T09:26:55.963830+00:00 (created-by): Created by claude
- 2026-12-20T09:27:07.303277+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-21T11:50:53.022030+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:effort_risk
- 2026-12-21T17:52:54.204960+00:00 (updated-by): Updated: section:notes
- 2026-12-22T07:17:55.558078+00:00 (updated-by): Updated: section:notes
- 2026-12-22T07:18:08.781491+00:00 (state-transition): State: pending → completed
