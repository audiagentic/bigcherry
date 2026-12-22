---
id: GLM07
order: 0
plan: run-glimmer-tp3
state: completed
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

Decide TP3 against TP2 on measurements, through the campaign acceptance and measurement-record conventions, on one release and one corpus.

**A/B.** ABBA order (TP2, TP3, TP3, TP2) on the same build to cancel drift. Record: single-stream tok/s and ms a step; 4- and 8-stream tok/s; TTFT at 8K and 128K with decode and prefill reported apart; sessions admitted at 32K and 262K. Draft acceptance is recorded but does not decide (it moves both arms alike).

**FFN sweep.** The split is configuration only, so each point is a manifest change on the same build: 30/30/18, 29/29/20, 28/28/22, 27/27/24 blocks. Modelled step at 8K and 262K sessions: 21.5 ms and 13.0; 21.2 and 13.3; 22.4 and 13.7; 23.6 and 14.0. The XTX-heavy end trades sessions for step time; if two points are within noise on step time, prefer the one with more sessions.

**Critical path.** For the winner, a VTP64-style trace: per-rank compute and all-reduce wait a step, against the modelled 17.6 / 17.6 / 17.8 ms compute and 3.4 ms waits. Waits near 5 ms cut TP3's lead from about 6 ms to about 4.5; a slower R9700 than the assumed 520 GB/s moves the best point toward 30/30/18.

**Decision.** Proposed rule (owner to confirm): ship TP3 if its single-stream step is at least 10% under TP2's and its 262K sessions are at least TP2's. Otherwise ship TP2 and archive GLM03 and GLM04's packages with the evidence.

## Code Samples & Guidance

Measurement table to fill:

```text
arm   split     step@8K ms  1s tok/s  4s tok/s  8s tok/s  TTFT 8K  TTFT 128K  sess 32K  sess 262K
TP2   even
TP3   30/30/18
TP3   29/29/20
TP3   28/28/22
TP3   27/27/24
```

## Files

Evidence under `docs/evidence/`; the shipped config's split if TP3 wins.

## Validation

Campaign acceptance on the exact candidate lane; measurement records.

## Effort & Risk

Medium; card windows. Risk: three-rank all-reduce waits above about 5 ms a step remove most of TP3's lead.

## Standards

- Campaign acceptance on the exact candidate lane and the measurement-record conventions (docs/reference/tooling/TOOLING.md).
- ABBA order, same build, same corpus; any point outside one build is not compared.
- The ship rule is the owner's to confirm before the decision is recorded.
- Modelled figures in this item are replaced, not averaged, by measured ones.

## Acceptance Criteria

A decision recorded here. Proposed rule (owner to confirm): ship TP3 if single-stream step time is at least 10% under TP2's and 262K sessions are at least TP2's; otherwise keep TP2 and archive the GLM03/GLM04 packages with the evidence.

## Notes

2026-12-20 planned from analysis only.

2026-12-21 (AEDT) TP2 control numbers from GLM02 windows A and B (two XTX, TP2 exact, i8 KV, 262,144 context at 4 sequences, same lane build with the six gqa 16 rows, bc-serve lane copy, greedy): single stream 47.4 tok/s, 21.1 ms a step (modelled 27.4); 4 streams 172 tok/s; prefill 1,599 tok/s at 8K (TTFT 5.0 s), 1,812 at 32K (18.6 s), 1,359 at 128K (103.6 s); kv capacity 4.00 sessions of 262,144 at 4 sequences (modelled 8.1 was at more sequences; re-measure the sessions column with max-num-seqs raised); with 7 DFlash2 drafts: 192.6 tok/s single, 304 tok/s 4 streams. TP3 has to beat these in an ABBA on the same build and corpus: the plan's rule needs a step at least 10% under 21.1 ms, so at most 19.0 ms, and sessions at 262K at least TP2's. Caveat: with 7 drafts 2 of 4 concurrent texts differed from their single-stream text under greedy decoding (window C isolates it); until that is understood, compare arms by single-stream and 4-stream throughput with no speculation first. The control must be re-run on the exact release the TP3 arm uses (the TP2 arm above used a local plugin build).

2026-12-21 (AEDT) the TP2 control's speculative text differences (GLM02 windows C and D) are near ties: margins 0.002 to 0.083 nats, inside the path-to-path logprob difference of up to about 0.10, which also appears between concurrent and single runs without speculation. So a TP2 against TP3 comparison must not use exact greedy text equality as its quality check; use a KLD against one common bf16 reference (reference to be chosen by the owner).

2026-12-22 (AEDT) recommendation (bigcherry-1, team lead): ship both layouts; three cards for long-context single-user work, two cards for several users. Three cards win on prefill (+22% at 132k with 8192 chunks against the best two-card arm), one-stream decode (-5% ms per step) and KV cache (3.70M against 2.36M tokens at a 1M limit, i8 KV); they lose at four streams (+9% ms per step). Prefill and decode evidence: docs/evidence/2026-12-22-glimmer-tp3-exchange (PR #3392); the 8192 chunk is not in the shipped config.

2026-12-22 (AEDT) DECIDED and completed (lead): both layouts ship, three cards for long single-user work and two cards for several users. Measurements are lab runs, not campaign acceptance records (docs/evidence/2026-12-22-glimmer-tp3-exchange). Of the FFN sweep only 6144,6144,7680 was run (prefill up, ms per step worse, rejected); the other splits and the critical-path trace were not done. GLM08 (token table and vision tower on the R9700) is dropped.

## Change Log

- 2026-12-20T05:40:01.944195+00:00 (created-by): Created by claude
- 2026-12-20T05:51:36.839662+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:standards
- 2026-12-21T00:34:49.649068+00:00 (updated-by): Updated: section:notes
- 2026-12-21T00:56:19.778300+00:00 (updated-by): Updated: section:notes
- 2026-12-22T04:17:45.873003+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:35:23.441321+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:35:31.884666+00:00 (state-transition): State: pending → completed
