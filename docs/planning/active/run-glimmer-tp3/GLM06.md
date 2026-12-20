---
id: GLM06
order: 0
plan: run-glimmer-tp3
state: pending
created-at: '2026-12-20T05:39:53.707628+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P1
work: M
---

# Glimmer 1.5 TP3 8/8/16 bring-up and identity on (XTX, XTX, R9700)

## Description

First TP3 Glimmer world with the GLM03-GLM05 chain and the existing three-rank collectives (rad0016, rad0017, rad0021, rad0032).

## Steps

1. Add `engines/radiance/configs/glimmer15-tp3-iq8r.yaml` from `qwen27b-tp3-q8` with `scheduler.tp_ownership: "kv=1,1,1;kvfirst=0,0,1;q=8,8,16;ffn=7424,7424,5120"`, TP3 all-reduce tunables pinned as in the 27B configs, i8 KV, DFlash2, tower in host RAM.
2. Start and read the ledger: per-rank weights and KV pools, rad0029's own-split lines, the common token count, the R9700's pool cut and free memory.
3. Greedy text on the fixed prompts equal to the GLM02 control; 4 concurrent streams correct; one 262K session; image and video prompts.
4. Identity: KLD and top-1 against the GLM02 TP2 control on the 42,761-position corpus used for the 27B TP3 promotion.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

The new config; evidence under `docs/evidence/` for the identity run.

## Validation

Startup ledger, greedy comparison, 4-stream and 262K runs without GPU faults, KLD run.

## Effort & Risk

Medium; card windows under the exclusive lease. Risk: mixed-arch drift beyond what rad0028 covers.

## Standards



## Acceptance Criteria

KLD mean, p99.9 and top-1 inside the 27B TP3 bands (0.00307, 0.084, 96.80%) or better; no GPU faults over the 4-stream and 262K runs; ledger within 2% of the design.

## Notes

2026-12-20 planned from analysis only.

## Change Log

- 2026-12-20T05:39:53.707628+00:00 (created-by): Created by claude
