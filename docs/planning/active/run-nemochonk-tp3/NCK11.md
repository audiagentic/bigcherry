---
id: NCK11
order: 0
plan: run-nemochonk-tp3
state: pending
created-at: '2026-12-21T11:49:12.834772+00:00'
breadth: ''
skill: advanced
created-by: codex
work: L
priority: P1
---

# Select three- and four-card profiles by sustained throughput and usable 1M cache

## Description

After NCK04, NCK08 and NCK10 choose the fastest correct layout at each usable cache target. A three-card result may be published provisionally while helper qualification is pending.

## Steps

1. Repeat the best three-card and helper layouts on one build across qualified cache formats. Freeze settings for paired tests, then tune speculative depth, chunking and batching separately.
2. Sweep 1/4/8/16 clients at 32K and 262K until admission fails. Increase real 1M sessions one at a time, then mix lengths. Use unique prefixes, reserve generation inside the context limit and distinguish queued from resident clients.
3. Check retrieval at depth, prefix resume, cancellation, sustained decode and memory high-water. Run a separate shared-prefix case.
4. Compare equal live workloads then saturation. Publish throughput versus usable tokens and whole sessions with p95 latency and confidence intervals.
5. Record a default and any distinct capacity profile only where the trade-off is reproducible.

## Detailed Solution & Technical Design

Hold quality and latency requirements fixed. Discard incorrect, unstable or silently spilling layouts. Maximize accepted aggregate output tokens/s at matched context and concurrency. Prefer three cards on ties. Keep a helper capacity option if it serves additional real sessions within latency limits. Confirm latency limits with the owner before promotion.

## Code Samples & Guidance

Per run capture exact input/output counts, live KV, peak allocator use, preemptions, TTFT, inter-token latency p50/p95, prompt tok/s, accepted output tok/s, step time and MTP acceptance.

## Files

docs/evidence/<date>-nck11-selection/, docs/design/nemochonk-nano-tp3-attention-rank.md section 11 and candidate YAMLs under engines/radiance/configs/.

## Validation

Same model, head, prompts and build. At least three repeated ABBA blocks on finalists with warmup excluded. Report run spread, confidence intervals and failures. Verify actual 1M fill and generation, no truncation or eviction, plus NCK04 and NCK07 gates.

## Effort & Risk

Large. Long prompts can saturate the indexer. Report explicit admission or quality limits and avoid extrapolating fractional sessions.

## Standards

Exclusive GPU lease and standard evidence with activation, build ID and exact configuration. Keep shipped profiles unchanged until promotion.

## Acceptance Criteria

A reproducible comparison identifies the throughput and capacity frontier, both dense endpoints, helper verdict, and cache recommendation at 1M. Count only completed live sessions. Document any unresolved limits and obtain confirmation of performance thresholds before promotion.

## Notes



## Change Log

- 2026-12-21T11:49:12.834772+00:00 (created-by): Created by codex
- 2026-12-21T11:51:11.165040+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria
