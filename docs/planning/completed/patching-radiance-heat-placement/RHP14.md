---
id: RHP14
order: 0
plan: patching-radiance-heat-placement
state: superseded
created-at: '2026-11-02T01:49:18.074244+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P3
---

# Parked: overlap helper round trips across MoE layers (cut fixed per-layer latency on short steps)

## Description

**Merged into [RSC56](../../active/run-serving-configuration/RSC56.md) on 28 December 2026.** What is left, what is known and when to resume are there. This page keeps the full design and history.

Each prefill or decode step crosses 48 MoE layers, each with a publish -> helper compute -> result round trip that the engine waits on before the next layer; on small steps (decode, short prompts) the fixed per-layer latency is a large share (6-stream decode: ~0.3-0.6 ms exposed helper wait per layer). Overlapping the next layer's non-MoE work, or pipelining two micro-batches so one's helper wait hides under the other's compute, would cut it. Parked until stage 1-3 placement shows what remains; recorded so the idea is not lost.

## Steps



## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation



## Effort & Risk



## Standards



## Acceptance Criteria



## Notes

Interacts with the v23 placement epochs (one epoch per step) and the CPU combine; any design must keep per-step epoch consistency (docs/design/moe-remote-placement-epochs-v23.md). Evidence: 2026-11-01 decode-step breakdown in docs/reference/engines/radiance/models/qwen3.8-flash-next.md.

2026-11-30 explicitly deferred, not rejected or implemented. Historical wait estimates do not establish current bottleneck. Reopen to pending only after ENG01/VTP54 same-step trace shows material exposed overlap opportunity beyond paired noise, after lower-risk within-layer RAD21 and launch-chain alternatives are assessed and RHP11/RHP12 relevant safety/performance gates resolved. Require dependency-correct cross-layer or microbatch schedule, immutable per-step epochs, exactly-once ticket lifecycle, card-free negative cases, paired quality/output and throughput/latency no-regression. No new persistent queue or second scheduler by default. See RV4790.

## Change Log

- 2026-11-02T01:49:18.074244+00:00 (created-by): Created by agent

## Ledger-events

- chg_20261102_014941_documented-the-r9700-idle-powe_8134
- 2026-11-02T01:49:53.151690+00:00 (updated-by): Updated: section:ledger-events

## Reviews

- RV4790
- 2026-11-30T00:44:04.933137+00:00 (updated-by): Updated: section:notes
- 2026-11-30T00:48:16.014645+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:15.965184+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:59:18.533368+00:00 (state-transition): State: pending → superseded
