---
id: NCK07
order: 0
plan: run-nemochonk-tp3
state: completed
created-at: '2026-12-20T09:26:10.746786+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P1
work: M
---

# TP3 bring-up and identity on (XTX, XTX, R9700)

## Description

Verify A with two XTX ranks for dense work and the R9700 for attention. Score both IQ8R TP1 and TP3 against the original native BF16 trunk with the original packed MXFP4 experts. Verify activation on the release pin.

## Steps

1. Build NCK02–06 with the native NCK04 result. Keep the same model and head as the control.
2. Start 204/204/104 with weighted compute. Verify only R9700 allocates attention KV, measure peak scratch, GDP, weights and free memory. Advance to 214/214/84 only with safe measured margins under load.
3. Exercise both compute endpoints and the dense-only crossover at a common fitting split. Check 4 streams, 262K, rank draft agreement and actual dispatch.
4. Check BF16 and each qualified cache separately against matching TP1 and the BF16 reference. Repeat after any new kernel.
5. Check #1416 fence and shuffle risks, 100 repeats and 30 minutes under load without faults.

## Detailed Solution & Technical Design

Use exact host exchange and BF16 KV. Keep the original 27B thresholds as diagnostics (direct TP3 vs TP1 mean KL 0.00307, p99.9 KL 0.084 and top-1 96.8%). The native BF16 trunk itself measured mean KL 0.005654 on A versus a separate R9700 recording. That cross-build screen cannot isolate quantization or assign a cause. The direct distance between quantized placements cannot show which is closer to the original model.

On 2026-12-22 the user approved replacing the numerical gate with paired comparisons to native BF16. Use one build for all three recordings with MTP disabled. For each scored position subtract IQ8R TP1 from candidate A for KL and top-1 agreement against the same native distribution. Resample whole documents together with replacement. Report p99.9 and exclusive matches separately. A mismatch between rank draft IDs is still a defect.

## Code Samples & Guidance

Record rank, allocated and peak MiB by category, local spans, output head, actual cache types, draft IDs and distinct first-token logprobs over 100 identical requests.

## Files

engines/radiance/configs/nemochonk-tp3-xtx-r9700.yaml; docs/evidence/<date>-nck07-tp3-bringup/.

## Validation

Record build IDs, model digests, identical token streams and a minimum of 12 documents across code, prose, chat and maths. Use 50,000 resamples with seed 20261222. Check the actual three-card ownership, 4-stream operation, greedy drafting comparison, cold retrieval near 250K and release activation. Record remaining stress-test gaps separately.

## Effort & Risk

Medium. Reduce experts on both XTX cards if peak workspace or session state erodes their safety margin.

## Standards

- Card time only under the exclusive GPU lease; evidence under `docs/evidence/` with build id and activation marker.
- Identity against the exact TP1 reference on the same corpus; no comparison across builds.
- Modelled figures in this item are replaced, not averaged, by measured ones; any figure not measured stays marked as modelled.

## Acceptance Criteria

TP3 serves four streams at 262144 tokens and is deterministic over 100 repeats. For the paired document bootstrap the 95% interval for mean KL change must include zero or favor lower candidate KL. The 95% interval for top-1 change must include zero or favor higher candidate agreement. Record the sample size and limits. A pass under this rule does not establish equivalence.

## Notes

2026-12-20 planned from analysis only.

First diagnostic A loaded XTX/XTX/R9700 after four gfx1100 registrations and explicit vocabulary spans. BF16 draft-off measured 20.45 single and 33.27 aggregate at 4, 631072 pooled tokens. See docs/evidence/2026-12-21-nck07-bringup. B retry and profiles queued. Matched build, quality, repeats, high water, MTP, long fills and soak remain open.

The managed nck10-qualified-01 control, BF16 draft off, recorded 7104 positions from four documents on the same IQ8R head. A mean KL 0.0062484, p99.9 0.107741, agreement 96.27%. B 0.0061640 / 0.114203 / 96.42%. Both fail the adopted bands. Exclude encoder placement in text-only KL. Investigating projection and reduction drift. Keep this gate open.

Diagnostic same-model control reproduced every TP1 top choice across 7104 positions. TP3 remained above KL limits even with all dense, shared and GDP layers on R9700 and replicated latent projection. See docs/evidence/2026-12-21-nck-decode. A 2/2/508 control exposed missing top_k validation. All ranks now reject any expert share below ten in the candidate patch.

Managed nck08-resident-01, same-head TP1, 7104 positions. A 164/164/184 mean KL 0.006699, p99.9 0.183892, top-1 96.26%. B 0.006363, 0.137988, 96.20%. All gates missed. Investigating residual divergence before promotion.

Native BF16 reference, 16 documents and 4202 positions, 164/164/184. Mean KL change +0.00025035, paired 95% interval [-0.00022645,+0.00067721]. Top-1 change 0 pp, interval [-0.633,+0.679] pp, 67 exclusive matches each. Paired gate passed on development build. See docs/evidence/2026-12-22-nemochonk/README.md.

The 2.12 build c965b654441e4c57f6e766daaa438922 repeated all three recordings with the corrected GDP kernel. Identical paired statistics. Both starts, canary, three rank spans, 100 equal first tokens and log probabilities and coupled block verification passed. Four slots and 1048656 pooled BF16 tokens. The 250K retrieval was on the development build. A continuous 30-minute soak was not run. See docs/evidence/2026-12-22-nemochonk/README.md.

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
- 2026-12-22T04:07:19.638782+00:00 (updated-by): Updated: section:description, section:detailed_solution, section:validation, section:acceptance_criteria
- 2026-12-22T04:43:23.237737+00:00 (updated-by): Updated: section:notes
- 2026-12-22T07:14:18.644646+00:00 (updated-by): Updated: section:notes
- 2026-12-22T07:14:30.474540+00:00 (state-transition): State: in_progress → completed
