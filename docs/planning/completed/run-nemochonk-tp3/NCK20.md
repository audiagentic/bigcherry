---
id: NCK20
order: 0
plan: run-nemochonk-tp3
state: deprecated
created-at: '2026-12-21T19:10:24.055990+00:00'
breadth: ''
skill: advanced
created-by: codex
priority: P2
work: M
---

# Compare Strata and BigCherry on matched NemoChonk workloads in isolation

## Description

Establish which Strata mechanisms warrant further work. Treat published figures as context. Separate changes in model pack, precision, topology and speculation from engine effects.

## Steps

1. Offline, inventory pinned versions, supported AMD Linux targets, pack formats, tokenizer, template, BOS and stop rules, head, KV, context and available CPU offload. Prepare a comparison manifest and shared prompt digests. Skip unsupported combinations explicitly.
2. Use isolated application roots, localhost ports, empty caches and independent logs under a GPU lease. Do not replace installed engines. Start with a short correctness check and identical raw prompt tokens where possible. Reject truncation, loops, missing output or unexpected backend fallback.
3. Run single R9700 first where supported, then matched card sets. Record resident weights, CPU work and actual device placement. Separate no-draft, native drafting, cold prefill and warm prefix reuse. Measure 4K and 32K with identical generation budgets before longer or concurrent runs.
4. For compatible finalists repeat paired timing blocks. Compare quality on common tasks. Separate unmatched pack or hardware results into descriptive tables. Log actual uncached depth and generation, never infer a full 1M fill from configured context.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

tools/lab/radiance/nck02_control.py, nck04_depth.py, nck11_load.py, existing engine comparison tooling and docs/evidence/. Use an external pinned Strata sandbox only.

## Validation

Check read-only model identity, prompts, token counts, cache hits, output quality, version, power state, CPU/GPU split and clean process shutdown. Record TTFT, prompt and output tokens/s, p95 gaps and memory. Match one-stream before four-stream trials.

## Effort & Risk



## Standards



## Acceptance Criteria

Publish a reproducible matched comparison or a precise compatibility gap. Label unmatched results and link only measured opportunities to NCK14–19. No engine replacement or profile promotion from this comparison.

## Notes

Deferred for this profile. Reopen when another engine can match the packed experts, INT8 head, cache, placements and workload for a controlled comparison. See docs/evidence/2026-12-22-nemochonk/README.md.

Drop the external engine arm from this decision. A matched packed container, cache and placement are unavailable for this comparison. Reopen with a reproducible matched control. See docs/evidence/2026-12-22-nemochonk/README.md.

## Change Log

- 2026-12-21T19:10:24.055990+00:00 (created-by): Created by codex
- 2026-12-22T07:19:13.172813+00:00 (updated-by): Updated: section:notes
- 2026-12-22T08:23:54.961179+00:00 (updated-by): Updated: section:notes
- 2026-12-22T08:24:03.080506+00:00 (state-transition): State: pending → deprecated
