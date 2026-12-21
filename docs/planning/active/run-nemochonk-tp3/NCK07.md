---
id: NCK07
order: 0
plan: run-nemochonk-tp3
state: in_progress
created-at: '2026-12-20T09:26:10.746786+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P1
work: M
---

# TP3 bring-up and identity on (XTX, XTX, R9700)

## Description

Use the pinned 2.11.0 lane with NCK02–06, including at least one qualified native cache path. Validate TP3 against the same-head TP1 reference before sweeps.

## Steps

1. Build NCK02–06 with the native NCK04 result. Keep the same model and head as the control.
2. Start 204/204/104 with weighted compute. Verify only R9700 allocates attention KV, measure peak scratch, GDP, weights and free memory. Advance to 214/214/84 only with safe measured margins under load.
3. Exercise both compute endpoints and the dense-only crossover at a common fitting split. Check 4 streams, 262K, rank draft agreement and actual dispatch.
4. Check BF16 and each qualified cache separately against matching TP1 and the BF16 reference. Repeat after any new kernel.
5. Check #1416 fence and shuffle risks, 100 repeats and 30 minutes under load without faults.

## Detailed Solution & Technical Design

The world is the 27B's: mixed gfx1100/gfx1201 with per-rank code selection and the shared rendezvous. Decode reduces are M x 3,072 bf16 (under 100 KB at 16 rows), the even one-shot; prefill uses rad0021's link weights with the R9700 behind its Gen4 x4 root port.

**Identity.** #1394 reports greedy drift between MTP and non-MTP and under batching, so the gate is KLD bands, not text equality: inside the 27B TP3 bands (KLD mean 0.00307, p99.9 0.084, top-1 96.80%). MTP drafts come from gathered logits; any draft mismatch between ranks is a defect, not noise.

**Upstream TP4 lessons** (#1416): a compiler-sunk shuffle chain corrupting two-shot reduces, stale reads without a full fence, and a nondeterministic int8 K-parallel tile on gfx1201. Run 100 identical greedy requests and count distinct first-token logprobs.

## Code Samples & Guidance

Record rank, allocated and peak MiB by category, local spans, output head, actual cache types, draft IDs and distinct first-token logprobs over 100 identical requests.

## Files

engines/radiance/configs/nemochonk-tp3-xtx-r9700.yaml; docs/evidence/<date>-nck07-tp3-bringup/.

## Validation

All five steps recorded on one build with its id; KLD and top-1 from the same corpus as the TP1 reference.

## Effort & Risk

Medium. Reduce experts on both XTX cards if peak workspace or session state erodes their safety margin.

## Standards

- Card time only under the exclusive GPU lease; evidence under `docs/evidence/` with build id and activation marker.
- Identity against the exact TP1 reference on the same corpus; no comparison across builds.
- Modelled figures in this item are replaced, not averaged, by measured ones; any figure not measured stays marked as modelled.

## Acceptance Criteria

TP3 serves correctly at 4 streams and 262K, deterministic over 100 repeats, with KLD and top-1 inside the 27B TP3 bands.

## Notes

2026-12-20 planned from analysis only.

First diagnostic A loaded XTX/XTX/R9700 after four gfx1100 registrations and explicit vocabulary spans. BF16 draft-off measured 20.45 single and 33.27 aggregate at 4, 631072 pooled tokens. See docs/evidence/2026-12-21-nck07-bringup. B retry and profiles queued. Matched build, quality, repeats, high water, MTP, long fills and soak remain open.

The managed nck10-qualified-01 control, BF16 draft off, recorded 7104 positions from four documents on the same IQ8R head. A mean KL 0.0062484, p99.9 0.107741, agreement 96.27%. B 0.0061640 / 0.114203 / 96.42%. Both fail the adopted bands. Exclude encoder placement in text-only KL. Investigating projection and reduction drift. Keep this gate open.

Diagnostic same-model control reproduced every TP1 top choice across 7104 positions. TP3 remained above KL limits even with all dense, shared and GDP layers on R9700 and replicated latent projection. See docs/evidence/2026-12-21-nck-decode. A 2/2/508 control exposed missing top_k validation. All ranks now reject any expert share below ten in the candidate patch.

Managed nck08-resident-01, same-head TP1, 7104 positions. A 164/164/184 mean KL 0.006699, p99.9 0.183892, top-1 96.26%. B 0.006363, 0.137988, 96.20%. All gates missed. Investigating residual divergence before promotion.

## Change Log

- 2026-12-20T09:26:10.746786+00:00 (created-by): Created by claude
- 2026-12-20T09:26:21.920658+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-21T11:50:36.174898+00:00 (updated-by): Updated: section:steps, section:code_samples, section:effort_risk
- 2026-12-21T11:51:44.484681+00:00 (updated-by): Updated: section:description

## Reviews

- RV9855
- 2026-12-21T13:41:11.145482+00:00 (updated-by): Updated: section:steps
- 2026-12-21T14:24:33.089117+00:00 (state-transition): State: pending → in_progress
- 2026-12-21T15:06:13.068313+00:00 (updated-by): Updated: section:notes
- 2026-12-21T16:33:32.772926+00:00 (updated-by): Updated: section:notes
- 2026-12-21T17:16:47.952687+00:00 (updated-by): Updated: section:notes
- 2026-12-21T17:49:37.413536+00:00 (updated-by): Updated: section:notes
