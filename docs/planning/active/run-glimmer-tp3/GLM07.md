---
id: GLM07
order: 0
plan: run-glimmer-tp3
state: pending
created-at: '2026-12-20T05:40:01.944195+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P1
work: M
---

# Glimmer 1.5 TP3 against TP2 A/B and FFN split sweep

## Description

Decide between TP3 8/8/16 and the TP2 control on measured numbers through the existing campaign acceptance and measurement-record conventions. Modelled (not measured): TP3 about 21.2 ms a step and 13.3 sessions at 262K against TP2's 27.4 ms and 8.1.

## Steps

1. Same release, same corpus, ABBA order: single-stream tok/s and ms a step, 4- and 8-stream tok/s, TTFT at 8K and 128K (decode and prefill reported separately), sessions admitted at 32K and 262K.
2. Sweep FFN blocks 30/30/18, 29/29/20, 28/28/22 and 27/27/24 by manifest change only; record step time and sessions for each.
3. Record a VTP64-style critical-path trace for the winner (per-rank compute and all-reduce wait) and compare with the modelled 17.6 / 17.6 / 17.8 ms and 3.4 ms.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

Evidence under `docs/evidence/`; the shipped config's split if TP3 wins.

## Validation

Campaign acceptance on the exact candidate lane; measurement records.

## Effort & Risk

Medium; card windows. Risk: three-rank all-reduce waits above about 5 ms a step remove most of TP3's lead.

## Standards



## Acceptance Criteria

A decision recorded here. Proposed rule (owner to confirm): ship TP3 if single-stream step time is at least 10% under TP2's and 262K sessions are at least TP2's; otherwise keep TP2 and archive the GLM03/GLM04 packages with the evidence.

## Notes

2026-12-20 planned from analysis only.

## Change Log

- 2026-12-20T05:40:01.944195+00:00 (created-by): Created by claude
