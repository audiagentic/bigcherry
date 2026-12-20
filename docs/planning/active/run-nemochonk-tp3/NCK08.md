---
id: NCK08
order: 0
plan: run-nemochonk-tp3
state: pending
created-at: '2026-12-20T09:26:33.374400+00:00'
breadth: ''
skill: intermediate
created-by: claude
priority: P1
work: M
---

# A/B and sweeps: TP3 against TP1, expert split, long-context prefill

## Description

Decide whether TP3 with attention on the R9700 is the NemoChonk layout, against the TP1 control (and TP2 on the XTX pair if a gfx1100 attention port exists). Sweeps the expert split and measures long-context TTFT, the design's main risk. Design: [docs/design/nemochonk-nano-tp3-attention-rank.md](../../../design/nemochonk-nano-tp3-attention-rank.md) sections 3, 4 and 10.

## Steps

1. ABBA: TP3 against TP1 on the same build: decode ms/step at 1 and 4 streams, TTFT at 8K, 32K, 128K, 262K, sessions admitted at 262K and 1M.
2. Expert split sweep 215, 205, 195, 185 a layer on the XTX cards (config only).
3. Heat-ordered expert placement against index order at the chosen split.
4. Prefill: indexer time on the R9700 at 128K and 262K; `long-prefill-token-threshold` and prefill chunk at 2K/4K.
5. Record the decision.

## Detailed Solution & Technical Design

Modelled at the design point: 16.2 ms a step at one stream (4 rows) and 22.9 ms at 4 streams of 32K, 13.6 sessions at 262K and 3.4 at 1M with i8 KV; the split sweep moves step time under 1 ms while sessions fall from 13.6 to 9.7.

**Proposed ship rule (owner to confirm):** TP3 is the NemoChonk layout if it admits at least twice the 262K sessions of the best other layout with all experts resident, its single-stream decode step is no more than 5% slower than that layout's, and its 262K TTFT is at most 1.5 times TP1's. Otherwise keep the best other layout and archive the NCK05/NCK06 packages with the evidence.

## Code Samples & Guidance

Result table:

```text
layout          split        ms/step 1s  ms/step 4s  TTFT 32K/128K/262K  sessions 262K / 1M
TP1 R9700       -            ...
TP3 design      215/215/82   ...
TP3             205/205/102  ...
TP3             195/195/122  ...
```

## Files

docs/evidence/<date>-nck08-ab/; the decision in this item's Notes.

## Validation

ABBA on one build and corpus; every point names its build id; the decision recorded with the rule applied.

## Effort & Risk

Medium. Risk: TTFT at 262K on one attention rank exceeds the rule; then test splitting indexer heads across ranks before giving up TP3.

## Standards

- ABBA order, same build, same corpus; any point outside one build is not compared.
- The ship rule is the owner's to confirm before the decision is recorded.
- Card time only under the exclusive GPU lease; evidence under `docs/evidence/` with build id and activation marker.
- Modelled figures in this item are replaced, not averaged, by measured ones; any figure not measured stays marked as modelled.

## Acceptance Criteria

A decision recorded here with the measured table and the rule as confirmed by the owner.

## Notes

2026-12-20 planned from analysis only. The ship rule is a proposal.

## Change Log

- 2026-12-20T09:26:33.374400+00:00 (created-by): Created by claude
- 2026-12-20T09:26:44.867019+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
