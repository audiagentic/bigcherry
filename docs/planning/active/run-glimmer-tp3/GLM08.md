---
id: GLM08
order: 0
plan: run-glimmer-tp3
state: pending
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



## Code Samples & Guidance



## Files

As GLM03/GLM04 for the token table; a new design for the tower mode.

## Validation

Each change measured on its own against GLM07's winner.

## Effort & Risk

Medium. Optional follow-up.

## Standards



## Acceptance Criteria

Kept only if it improves sessions or image TTFT without a step-time regression.

## Notes

2026-12-20 planned from analysis only.

## Change Log

- 2026-12-20T05:40:10.234708+00:00 (created-by): Created by claude
