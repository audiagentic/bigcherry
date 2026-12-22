---
id: NCK08
order: 0
plan: run-nemochonk-tp3
state: completed
created-at: '2026-12-20T09:26:33.374400+00:00'
breadth: ''
skill: intermediate
created-by: claude
priority: P1
work: M
---

# Measure XTX-only versus three-way dense work and optimize expert placement

## Description

After NCK07 isolate dense participation inside the same TP3 engine. Feed the best latency and capacity points into NCK10 and NCK11.

## Steps

1. Hold model, cache, MTP, vocabulary, batch, routing map, expert counts and R9700 attention fixed. Compare 6144/6144/0 against 4864/4864/2560 with GDP 10/10/4 and shared 1536/1536/1024 unchanged.
2. Cross GDP 12/12/0 with 10/10/4 and shared 2048/2048/0 with 1536/1536/1024. Include both full endpoints. Screen intermediate and balanced cases in design section 5.
3. Sweep 184,194,204,214 whole experts per XTX on finalists, remainder on R9700. Compare index and heat placement. Retain safe margins.
4. Measure 1 and 4 streams, 8K/32K/128K/262K TTFT, indexer time, rank compute and waits. Tune 2K/4K chunks separately. Include TP1 and feasible standalone TP2 controls.
5. Record finalists and repeat their controls on the NCK11 build.

## Detailed Solution & Technical Design

Separate one-factor comparisons from overall winners. Report generated tokens/s, tokens/step and ms/step together. Track host misses and keep the three-card resident control for every helper comparison.

## Code Samples & Guidance

For each run record GDP, dense and shared spans, expert map, cache bytes, peak headroom, TTFT, decode and aggregate throughput.

## Files

docs/evidence/<date>-nck08-ab/ and the finalist table in this item's Notes.

## Validation

Repeated matched ABBA runs with the same corpus and build. Verify actual spans and zero-work ranks in traces. Explain rejected cases.

## Effort & Risk

Medium. Risk: TTFT at 262K on one attention rank exceeds the rule; then test splitting indexer heads across ranks before giving up TP3.

## Standards

Exclusive GPU lease. Preserve build ID, activation, raw runs and matched prompts. Report modeled and measured data separately.

## Acceptance Criteria

Publish both dense endpoints, independent GDP and shared effects, expert sweep and measured finalists for NCK11. Final promotion belongs to NCK11.

## Notes

2026-12-20 planned from analysis only. The ship rule is a proposal.

Leased diagnostic A then B on the IQ8R head and MXFP4 body, BF16 KV, draft off. With the gfx1100 grouped port A reached 59.50 single and 143.47 four aggregate, B 59.67 and 142.80. The original XTX down projection cost 7197 of 13121 profiled ms. See docs/evidence/2026-12-21-nck08-ab for the 32K prefill regression, build limitations and remaining qualification. Keep both arms and the 204/204/104 control through same-build quality, ABBA, placement, helper and depth checks.

At 164/164/184 the original common split incurred 41.26 / 43.78 GiB incoming on the R9700 in diagnostic A/B. A local rank-resident allocator used 9267 MiB KV on that rank, restored all experts and reported 1048672 pooled tokens. Diagnostic A 61.71 single / 158.27 aggregate, 4.22 GiB R9700 free. See docs/evidence/2026-12-21-nck08-resident. Matched qualification remains open.

Same grouped kernel with a per-rank resident allocator eliminated 41.26/43.78 GiB of H2D traffic on R9700 at 164/164/184. A then B delivered 61.71/158.27 and 61.97/158.69 tokens/s with 1048672 pooled tokens, zero expert transfers on all three ranks. See docs/evidence/2026-12-21-nck08-resident. Diagnostic only.

Follow-up profiles show 2363/4874 ms in rank 0 up/down experts and 61.5% of R9700 time in collectives in A decode at 164. At 154/154/204, A then B gave 62.34/165.13 and 62.61/164.99. At 150/150/212 they gave 62.60/167.88 and 62.77/168.03. No migrations. The narrower R9700 margin suggests 154 for further controls. See docs/evidence/2026-12-21-nck-decode.

Matched dense A then B at 150/150/212 reached 128.85/353.91 and 129.47/361.03 solo/four. The GDP and shared screens found no repeatable improvement. NCK18 restored residency at 164/164/184 with three draft tokens. Select A on the paired evidence. Reopen if B improves materially at matched quality. See docs/evidence/2026-12-22-nemochonk/README.md.

## Change Log

- 2026-12-20T09:26:33.374400+00:00 (created-by): Created by claude
- 2026-12-20T09:26:44.867019+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes

## Reviews

- RV9845
- 2026-12-21T11:50:45.624041+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:standards, section:acceptance_criteria
- RV9856
- 2026-12-21T13:41:58.874946+00:00 (updated-by): Updated: section:steps
- 2026-12-21T15:56:53.953773+00:00 (state-transition): State: pending → in_progress
- 2026-12-21T15:57:11.004438+00:00 (updated-by): Updated: section:notes
- 2026-12-21T16:33:41.619540+00:00 (updated-by): Updated: section:notes
- 2026-12-21T16:45:31.102153+00:00 (updated-by): Updated: section:notes
- 2026-12-21T17:21:35.653554+00:00 (updated-by): Updated: section:notes
- 2026-12-22T07:26:01.707883+00:00 (updated-by): Updated: section:notes
- 2026-12-22T07:26:13.442465+00:00 (state-transition): State: in_progress → completed
