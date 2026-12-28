---
id: RUM71
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-23T05:32:47.284361+00:00'
breadth: ''
skill: ''
created-by: gpt
priority: P2
work: M
---

# Assess every active downstream Radiance fork against upstream and BC

## Description

**Later.** Set aside on 25 December 2026 after the [first pass](../../../evidence/2026-12-23-radiance-fork-assessment/README.md). Resume with the branch heads that pass marked as not yet read, before the next upstream bump or when kernel work needs ideas. Open, but nobody works on it now.

Complete the incomplete 2026-12-23 discovery pass. Read-only audit; independent of RUM70 (BC owns source, fork is generated publication).

## Steps

1. Enumerate all Codeberg fork pages, GitHub imports and other hosts, including relevant branches and descendants. Exclude BC, unchanged mirrors and forks without original activity in 90 days. Record exclusions and access gaps.
2. Fetch refs in scratch; record heads, dates, merge bases and unique diffs; deduplicate rebased/squashed changes against upstream, other forks and current BC pin/source.
3. Assess kernels, GPU/MoE, prefill/decode, quantisation, cache, models and API. Record licence, risks, performance evidence, BC overlap, recommended disposition and cheapest test; prefer native plugins/extensions.
4. Map useful changes to existing plans or focused follow-ups.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

docs/evidence/<date>-radiance-fork-assessment/README.md; scratch mirrors under work root; engines/radiance/ (read only).

## Validation

Source refs for every finding; distinguish measured and claimed gains. No GPU/build required. Report incomplete enumeration explicitly.

## Effort & Risk



## Standards



## Acceptance Criteria

- [ ] All discoverable active forks accounted for with exclusion register and access gaps.
- [ ] Detailed per-fork/per-change table with commits, files, overlap, licence and disposition.
- [ ] Reviewed report committed and useful findings assigned; unresolved gaps stay open.

## Notes

## Change Log

- 2026-12-23T05:32:47.284361+00:00 (created-by): Created by gpt
- 2026-12-25T10:31:00.955755+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:20:28.041017+00:00 (state-transition): State: deferred → pending
