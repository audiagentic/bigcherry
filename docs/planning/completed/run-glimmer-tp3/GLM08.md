---
id: GLM08
order: 0
plan: run-glimmer-tp3
state: deprecated
created-at: '2026-12-20T05:40:10.234708+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P3
work: M
---

# Optional: Glimmer token table and vision tower on the R9700

## Description

After rad0029's own split the R9700 keeps about 9.6 GiB free in the 8/8/16 layout. Two uses: the whole 2.69 GB token table (`emb=0,0,202048`; modelled 14.3 sessions at 262K with no step cost) and the 3.35 GiB vision tower with its output broadcast (faster image prefill than host RAM). The tower needs a single-rank tower mode that Radiance lacks today.

## Steps

1. Token table: the `emb` key from GLM03; measure sessions and step time against GLM07's winner.
2. Tower: design a single-rank tower mode only if image TTFT with the tower in host RAM is a problem.

## Detailed Solution & Technical Design

After rad0029's own split the R9700 keeps about 9.6 GiB unused in the 8/8/16 layout, because its KV pool is cut to the XTX token count. Two optional uses, each measured alone against GLM07's winner.

**Token table.** The bf16 token table is 2.69 GB. A lookup is a gather, so holding all of it on the R9700 (`emb=0,0,202048`) adds almost nothing to a step: the XTX ranks contribute zeros to the embedding all-reduce. It frees about 855 MiB on each XTX, which goes to KV: modelled 14.3 sessions at 262K against 13.3. Needs GLM03's `emb` key; refused for a plugin that ties the table to the output head.

**Vision tower.** The 3.35 GiB tower in host RAM leaves image and video first-token time unmeasured and probably slow. On the R9700 alone, with its output broadcast to the other ranks, it would fit in the free memory. Radiance has no single-rank tower mode today, so this starts with a design, and only if GLM06's image TTFT is a problem.

## Code Samples & Guidance

```yaml
    tp-ownership: "kv=1,1,1;kvfirst=0,0,1;q=8,8,16;ffn=7424,7424,5120;emb=0,0,202048"
```

## Files

As GLM03/GLM04 for the token table; a new design for the tower mode.

## Validation

Each change measured on its own against GLM07's winner.

## Effort & Risk

Medium. Optional follow-up.

## Standards

- Each change measured on its own against GLM07's winner, same build, ABBA.
- Kept only with a sessions or image-TTFT gain and no step-time regression.
- A single-rank tower mode is a new design document before any code.

## Acceptance Criteria

Kept only if it improves sessions or image TTFT without a step-time regression.

## Notes

2026-12-20 planned from analysis only.

2026-12-22 (AEDT) dropped with GLM07's decision: optional, nothing built or measured. Reopen if Glimmer sessions at long context or image first-token time become a complaint.

## Change Log

- 2026-12-20T05:40:10.234708+00:00 (created-by): Created by claude
- 2026-12-20T05:51:45.023366+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:standards
- 2026-12-22T05:35:23.555138+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:35:32.040222+00:00 (state-transition): State: pending → deprecated
