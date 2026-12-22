---
id: NCK11
order: 0
plan: run-nemochonk-tp3
state: completed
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

Four cold clients at 32K, A with 184/184/144, 1536 decode tokens each. Default scheduled at most three decoding together, 53.07 aggregate including prompt time. With interleave 0, 36.22s simultaneous decode and four complete replies, 64.87 aggregate and 57.82s p95 first token. Single-slot BF16 A with grouped XTX and per-rank allocation passed cold 32256 and 261632 prompt retrieval, no expert transfers. Not yet a managed qualification.

4x32K cold at 184/184/144 A with busy chunk 512 and one decode-only step had 64.12 aggregate tok/s, max stream gap 0.74s and four active decoders for 39.57s. Separate disconnect acknowledged in 105 ms. Replay and four shared-prefix requests hit 28672 tokens apiece, 162.09 aggregate including partial prefill.

After waiting for the running journal state, nck04-masked-02 completed two independent cold 1048576-token BF16 sessions (1047552 input + 1024 output each). A 204/204/104, zero preemptions, no staging, 26.74 s of concurrent decode, 35.4 and 38.2 tok/s. The R9700 KV pool holds 2097248 tokens in 18.07 GiB. Use the experimental nemochonk-tp3-pair-2x1m configuration. Capacity is separate from the open NCK07 gate.

Choose A 164/164/184, BF16, stock power and MTP3 for four 262144-token slots. Matched development trial recovered three codes from 250000 cold tokens, first token in 100.69 s, no expert transfers. Retain the undrafted two-session 1M profile as a separate capacity experiment. See docs/evidence/2026-12-22-nemochonk/README.md.

Select A with four BF16 slots and separate undrafted pair capacity trial per NCK04/07/08/10/18. Both 1M sessions completed on the capacity layout. No full long-context ABBA matrix, all-length saturation sweep or latency SLA was established. The reported short samples exceeded 130 solo and 300 aggregate. Long prefill fell short of 4000 prompt tok/s. Treat these as observed results for the chosen workload, without extrapolating service guarantees. See docs/evidence/2026-12-22-nemochonk/README.md.

## Change Log

- 2026-12-21T11:49:12.834772+00:00 (created-by): Created by codex
- 2026-12-21T11:51:11.165040+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria
- 2026-12-21T16:33:55.687004+00:00 (state-transition): State: pending → in_progress
- 2026-12-21T16:45:43.095298+00:00 (updated-by): Updated: section:notes
- 2026-12-21T17:17:12.907019+00:00 (updated-by): Updated: section:notes
- 2026-12-21T18:47:20.134288+00:00 (updated-by): Updated: section:notes
- 2026-12-22T04:45:58.308290+00:00 (updated-by): Updated: section:notes
- 2026-12-22T08:27:37.227146+00:00 (updated-by): Updated: section:notes
- 2026-12-22T08:27:46.790798+00:00 (state-transition): State: in_progress → completed
