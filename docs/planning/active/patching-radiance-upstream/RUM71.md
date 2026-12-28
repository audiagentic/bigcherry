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

## Taken from the forks: Glimmer's windowed decode in 16/8 (started 28 December 2026)

One item starts ahead of the rest of this audit: `ErikBAndersen/radiance` branch `pr-glimmer-windecode`
(18998ce49, Apache-2.0), which runs h128/gqa16 sliding-window layers at `q_len <= 16` on the matrix-core decode kernel.
On the R9700 its int8 and bf16 forms took 2.5 to 5 times less time a launch than the scalar windowed kernel (32 query
heads over 2, warm, one sequence). Its rows do not serve the 16/8 cache.

Design: one BC row, `attn_decode_h128_gqa16w_b16i8kv_bc`, in `libr4d-bc` (gfx1201). Only the launcher is new; the
kernels are the pinned decode templates with `WIN = 1` and the 16/8 layout, which the full layers' row already uses
with `WIN = 0`. Taken from the fork: the sixteen-wave height, the segment law and the constraint band. Causal only, and
it ranks above the windowed row, which keeps longer queries. Attribution goes in the unit's header.

Keep it only if, against `attn_window_h128_gqa16_b16i8kv_bc` at one KV head a rank: the reference cases pass, no
measured point is slower, and a served Glimmer step is correct and no slower.

Result, 28 December: all three held ([measurements](../../../evidence/2026-12-28-glimmer-windowed-decode-16-8/README.md)).
