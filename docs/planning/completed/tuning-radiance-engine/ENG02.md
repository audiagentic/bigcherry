---
id: ENG02
order: 0
plan: tuning-radiance-engine
state: superseded
created-at: '2026-11-10T13:11:37.675845+00:00'
breadth: ''
skill: basic
created-by: agent
priority: P1
work: S
---

# Flash-Next speculation depth: one calibrated policy-ON production decision

## Description

Absorbs ENG08. One current-build policy-ON depth sweep with a shared fixed depth-3 reference and targeted depth-3/4 decision. Current policy calibration key v3 is ordered card architecture/VRAM, model and version; it excludes speculation depth. Measurement conditions and plan identity separate. No duplicate calibration record or arbitrary key extension. RHP12/RHP09 qualify actual policy ON, RSC27 owns first-run calibration, VTP40 dense speculation separate. Historical OFF and adaptive-window results are not ON acceptance.

## Steps

1. Verify native calibration reader, actual source/model/plan and matching ON feature state. Reuse valid current record for both depths; fail closed or route exact blocker to RHP09/RSC27, no second store. 2. Test fixed depths 0..5 on established prompts, 1/6 streams, fresh launches and shared depth3 baseline. Depth3/4 ABBA at least two launches per arm, 8 sessions/256K plus cold27K and doc44K TTFT. 3. Verify replay above depth1, proposed/accepted distribution, ms/step, target tokens/step, throughput, wall time, prefill/TTFT, VRAM, heat/admission and MEN05 quality. 4. Change only flashnext-4gpu native YAML depth if measured ON benefit exceeds noise without regression; otherwise retain3 or record missing ON proof. Do not rerun closed adaptive ceiling experiment.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Current policy calibration inputs and record reader checked, identical current ON record valid and actual feature state proven at each depth, source/model/build/plan/power matched. Fresh launches for 0..5, fixed3/4 ABBA at least 2 launches per arm, 1/6 streams, 8 sessions/256K, cold27K/doc44K; replay, work distribution, TTFT and independent MEN05 quality/coding. Reuse compatible receipts only; policy OFF cannot satisfy.

## Effort & Risk



## Standards



## Acceptance Criteria

One current policy-ON multi-depth result with actual activation and replay; fixed depth4 changes only if paired 3/4 acceptance above noise, no prefill/TTFT, multistream or quality regression; otherwise retain depth3 with measured no-go or explicit unresolved ON blocker. No global default or duplicate store. Archived ENG08 all acceptance retained; owner hold until applicable live placement qualified and authorized.

## Notes

Memory: MTP acceptance over several prompts. Source: gateway prior-work audit 2026-11-10.



2026-11-20 reconciliation: the existing Nov 11 sweep was live policy OFF and remains historical. ENG08 owns the calibrated policy-ON depth-3 vs depth-4 A/B; this item retains its unique policy-ON multi-depth evaluation at 0,1,2,3,5. No OFF result is reclassified as ON.

2026-11-30 RV4859: ENG08 absorbed. plan_cache.cpp:460-501 key v3 fields engine_cards, helper_cards, model, policy_key_version; depth excluded; live_policy_ingest.cpp:296-303 refuses duplicate complete row. Do not confuse plan key with calibration key. Native YAML num-speculative-tokens replaces historical config TOML. Historical OFF fixed4 +4.5% 1s/+9.5%256K tie6; adaptive ceiling4 tracks4, ceiling5 loses; no new ON pass. Preserve original depth0..5 results and ENG08 archive, no calibration bypass.

Historical original scope before consolidation (not execution instructions):


Qualify MTP depths on the current flashnext-4gpu Radiance build with live placement policy confirmed ON. The Nov 11 depth 0..5 result below was policy OFF and remains historical evidence only; it is not policy-ON acceptance and cannot be combined with ENG08's later policy-OFF depth-4 result as though they were one sweep. ENG08 owns the calibrated policy-ON depth-3 versus depth-4 production decision. ENG02 retains the distinct multi-depth policy-ON decision for 0,1,2,3 and 5; coordinate depth 3 baseline with ENG08 and do not duplicate depth-4 calibration/A-B.

### Original Steps

1. Confirm current source/build/model/manifest and feature state. Record exact policy key and require live placement ON for every accepted arm; keep policy-OFF history separately labelled.
2. Under a later exclusive GPU lease, test depths 0,1,2,3 and 5 across the established prompt set and one-/six-stream workloads. ENG08 alone owns the depth-3 vs depth-4 calibrated ABBA production decision; share its matching depth-3 reference rather than starting duplicate depth-4 arms.
3. Use fresh launches per distinct depth, verify MTP replay for depths above 1 and record ms/step, target tokens/step, proposed/accepted distribution, throughput, prefill/TTFT, VRAM, heat and admission state.
4. Report per-depth decision and whether depth 3 remains the supported default alongside ENG08's separate depth-4 decision. Do not change global defaults based on policy-OFF evidence.

### Original Detailed Solution & Technical Design



### Original Code Samples & Guidance



### Original Files



### Original Validation

Tables for policy-ON depths 0,1,2,3,5 across the established prompts with source/build, manifest, feature state and plan key. ENG08 supplies the distinct depth-4 ABBA/calibration result. MTP replay passes for each depth above 1; accepted/proposed work and prefill/TTFT are recorded.

### Original Effort & Risk



### Original Standards



### Original Acceptance Criteria

A current policy-ON result supports the targeted depth choice across multiple prompts and one-/six-stream workloads, with MTP activation and acceptance distribution verified. Depth 4 is decided only through ENG08's separate calibrated A/B. Historical policy-OFF tables remain clearly labelled and cannot satisfy this item.

2026-12-19 plan pass: the MEN05 quality gate needs a second engine (llama.cpp), which is paused (docs/planning/LLAMACPP_PAUSE.md). Repointed: quality is RAD08 plus the coding-task set; MEN05 is not a gate. Per the ENG18 switch the Flash-Next speculation depth now sits with ENG18 stage 3; reconcile there before any default change.

## Programme note 2026-12-16

Row-budget and depth experiments are the least supported slice (docs/design/radiance-speed-slices-20261216.md slice 5): the +3-5% estimate assumed an unmeasured geometric acceptance; even the sign is unknown. First piece is same-prompt 4/6/8-row arms with per-position acceptance, unique expert routes, helper latency and ms per accepted token. Qwen4 depths other than 3 (and 7 on IQ4R) do not plan; that is closed under ENG20.

## Result 2026-11-11 (flashnext-4gpu, live policy OFF for every arm, 6 one-stream and 3 six-stream seeds)

| Depth | 1-stream tok/s | acceptance | ms/step | 6-stream tok/s | acceptance |
|---|---|---|---|---|---|
| 0 | 51 | - | 19.4 | 225 | - |
| 1 | 87 | 0.862 | 21.5 | 283 | 0.843 |
| 2 | 110 | 0.774 | 23.1 | 322 | 0.749 |
| 3 | 123 | 0.694 | 25.2 | 339 | 0.643 |
| 4 | 129 | 0.606 | 26.5 | 343 | 0.604 |
| 5 | 112 | 0.456 | 29.2 | 291 | 0.504 |

Depth 5 is clearly worse. Depth 4 is +5% over depth 3 on one stream and +1% on six streams (inside run-to-run noise at six streams). The depth is part of the plan and calibration key, so moving the default from 3 to 4 invalidates the calibrated live-placement policy and needs a fresh calibration; the gain does not pay for that. **Decision: keep the default at 3.** Re-measure depth 4 only together with the next recalibration. The same depth-4 arm on the patched kernel (7.0.13-gfxoff) gave 129/339 tok/s, so the kernel change does not move decode.

## Change Log

- 2026-11-10T13:11:37.675845+00:00 (created-by): Created by agent

## Reviews

- RV4240
- 2026-11-20T02:29:55.302868+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- RV4859
- 2026-11-30T03:49:24.320306+00:00 (updated-by): Updated: section:title, section:description, section:steps
- 2026-11-30T03:49:32.185015+00:00 (updated-by): Updated: section:validation, section:acceptance_criteria
- 2026-11-30T03:49:39.660392+00:00 (updated-by): Updated: section:notes
- 2026-11-30T03:56:40.482039+00:00 (updated-by): Updated: section:notes
- 2026-12-02T01:11:38.721669+00:00 (updated-by): Updated: section:description, section:steps
- 2026-12-15T20:15:36.575577+00:00 (updated-by): Updated: section:notes
- 2026-12-19T00:50:16.762932+00:00 (updated-by): Updated: section:notes
- 2026-12-19T07:40:24.562311+00:00 (state-transition): State: pending → superseded
