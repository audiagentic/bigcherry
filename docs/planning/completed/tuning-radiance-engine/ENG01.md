---
id: ENG01
order: 0
plan: tuning-radiance-engine
state: superseded
created-at: '2026-11-10T13:11:33.523674+00:00'
breadth: ''
skill: intermediate
created-by: agent
priority: P1
work: M
---

# Measure the exposed engine and helper critical path across serving loads

## Description

One shared attribution campaign absorbs ENG03 and VTP54. Use installed candidate and independent matched unprofiled control, actual model/layout/provider/phase and policy state. Rank exposed engine, helper compute, protocol/transport, host/scheduler, draft and idle costs, not sums of overlapping events. Only run missing cells, no new tracer or blanket kernel sweep. RAD10 correctness independent; VTP55 consumes admitted helper opportunities.

## Steps

1. Resolve exact runtime members (BRBC05), source/ABI, measured key, power, topology and policy; ON only for independently qualified scope, otherwise frozen/off diagnostic with missing ON evidence explicit. 2. Profile cold/document prefill and 1/2/4/6/8-stream decode on R9700 engine with XTX helpers; record step work, accepted tokens, expert/row counts, stage distributions. Include four-GPU 6/8-stream tail split with existing ENG05 lane stamps (512 input/96 output). 3. Pair matched unprofiled references; correlate same-step durations in valid clock domains, separate overhead, exposed wait and unexplained remainder. 4. Rank worst scaling stage and Amdahl bound versus paired noise and declared minimum worthwhile gain; route only justified fixes to existing owners.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Policy-on identity and runtime activation are recorded with source/build/ABI, model, topology and measured-plan key. Per-op tables cover cold/document prefill and one-/six-stream decode; matched unprofiled references report dispersion. Correlated timestamps distinguish exposed CPU wait from overlapping GPU event totals; diagnostic overhead is stated.

## Effort & Risk



## Standards



## Acceptance Criteria

A current production R9700-engine/two-XTX-helper per-op attribution and matched unprofiled baseline are recorded. The exposed path, operator shares and maximum Amdahl bound are explicit. Each kernel candidate has a written admission/rejection against paired noise and a declared minimum worthwhile gain. No kernel implementation is admitted without this gate.

Transferred ENG03: matched 1/2/4/6/8-stream same-prompt runs, exact effective settings and plan key, accepted/output tokens per step, step latency vs aggregate/per-stream throughput, stage time and work counts, identify worst scaling stage and explicit fix go/no-go. Transfer VTP54: flashnext-4gpu 6 and 8 streams at 512-token prompts/96 new tokens; per helper and layer p50/p95 GPU, engine wait, publish, wait bookkeeping and finish; compare per-pass sum of slowest per-layer helper duration with exposed engine wait. Use only mailbox_stamp_ok, do not subtract different clock origins or sum parallel waits; report protocol, compute and unexplained split with uncertainty and basis, not fitted whole-run averages. Current trace-only lab admission exists in source but verify actual start/power constraints; no bypass. BRBC05 exact members and same-pin matching, independent RAD10 cancellation/fairness; release acceptance MEN17 does not require broad optimization sweep.

2026-11-30 RAD21 deferred until current exposed helper wait plus captured C1 cost model and C2 standalone independent bulk-slot probe prove gain; do not infer concurrency from metadata ring. Keep existing single-chunk path. RWQ01/05 deferred until current actual multi-rank transport costs justify new codec; no mandatory Flash-Next TP2 requalification.

Transferred MEN01/MEN02 independent acceptance: current supported IQ8R/IQR Qwen 27B native DFlash2 on actual R9700, current pin/build/model/quant/KV/context, native /completion and llama-compatible API identical prompt/tokenizer/sampling/reference client; TTFT/prefill/decode, variation and hashes/logits or explicit noncomparability; compare historical reference only when matched. Reuse existing same-condition 24K prefill kernel census and reference census if valid, otherwise capture missing Radiance 24K rocprofv3 attribution in same dense campaign with separate unprofiled control. Explain which kernel family and architecture causes measured prefill difference, not aggregate or old container speed. RCS27 current per-card actual coverage, MEN17 health/install and MEN05 independent quality. No new llama.cpp run or scope change without separate authorization; if matched reference missing, keep comparison noncomparable, not pass.

## Notes

Source: gateway prior-work audit 2026-11-10; my first attempts: runs/engine-profile-policy-on.

2026-11-26 next execution roadmap (docs/planning/NEXT_EXECUTION_ROADMAP.md; main 725bd8951). Assumes native YAML serving cutover and initial min-cap qualification accepted; does not claim they are done. First performance decision gate: overlay 2020.17.0 parity within 1.7% of old baseline; no current measured causal speedup. Profile existing installed release with matched unprofiled control, actual policy state (frozen if not qualified), rank/helper timing and exposed overlap. ENG03/VTP54 reuse same measurement, no independent repeated run. Quality/cancel under RAD10. Prioritize actual bottlenecks, not blanket kernel sweep.

2026-11-30 RV4832: ENG03 and VTP54 absorbed. Existing ENG05 one-stream stamps measured absolute protocol 2.75 ms/26 ms and trace overhead +0.48 ms, not causal v26 loss. Native trace-only lab path exists; actual start and power constraints remain unverified. Use frozen/off when live policy not qualified; do not promote diagnostic run to ON pass.

2026-11-30 RV4862: absorbs RAD49 topology attribution and provenance gap. Historical XTX-engine TP2 + R9700 helper negative 1945 vs3100 pp and72 vs46ms six streams, capacity 6x65K vs8x262K confounds; no promotion/retest. Preserve archived RAD49 compact table and linked run names; original rad49-findings/3card-split/tp-prefill-prof/4gpu-regress raw paths not located in inspected tree/work root; verify exact receipts if later cited, do not treat as current proof. Actual reach/phase shares diagnostic only. Current primary configs TP1 R9700. Remaining mechanism owners RAD43/VTP37, RAD23, RHP09/16, VTP55; external Strata only MEN05 if qualified.

2026-12-15 rewrite: the attribution now exists for the trunk and the handoff (aql-stamp #2943, per-op reducer #2947, helper TRACE split #2952, docs/design/radiance-handoff-layer-cost.md). It shows the Flash-Next trunk (~15 ms, ~310 us a layer, ~25 small dispatches, about half ordered at ~3.2 us a gap; hc_read_g_down 3.2, hc_write 2.8, hc_up_w 1.9, quant and gemm_i8 8.6 ms a step) and Qwen4 (~266 us a layer) as the largest exposed cost. This item is carried by trunk slice 1 of the consolidated Radiance plan.

2026-12-19 plan pass: the cross-engine (Strata/GGUF, llama-compatible) comparison arm is paused with llama.cpp work (docs/planning/LLAMACPP_PAUSE.md) and is not a gate. Quality gate: RAD08. Install health gate: Gate E (MEN17 is superseded). Keep the Radiance critical-path measurement; feeds ENG21 and VTP36.

2026-12-19 transfer from RAD43 (its RAD45 text): measure 6 concurrent prompts of about 900 tokens each, time to the last first token, with actual captures.

2026-12-24 (AEDT) superseded, lead's decision. The hand-off part is ENG21 (split measured on 2026-12-17), the 27B on three cards is VTP36, Glimmer on three cards is GLM15. The six-prompt test moved to ENG21 step 6. Not carried over: the 6 and 8 stream stage tables per helper and the 24K prefill comparison of the 27B on the R9700; nothing asks for them now, and the comparison with llama.cpp is paused.

## Programme note 2026-12-16 (speed slice list)

Engine-speed programme order (docs/design/radiance-speed-slices-20261216.md): (1) prefill free measurements from /stats and step gaps (stager slack; the 2.1 s outside engine steps on the two-XTX layout stays open); (2) dispatch-stamp attribution over Flash-Next's real decode critical path, before any fusion or prefetch design; (3) Qwen4 tp2 collective (about 1.3 ms of 13.5 ms at IQ8R: collective latency per call, overlap with independent work); (4) Flash-Next hand-off split by stamps and helper route counters. This item owns the measurements; narrow its scope to attribution first.

## Change Log

- 2026-11-10T13:11:33.523674+00:00 (created-by): Created by agent

## Reviews

- RV4235
- 2026-11-20T02:19:41.977225+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-11-25T18:51:48.552284+00:00 (updated-by): Updated: section:notes
- RV4832
- 2026-11-30T02:47:31.122061+00:00 (updated-by): Updated: section:title, section:description, section:steps
- 2026-11-30T02:47:38.440569+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T02:48:17.310418+00:00 (updated-by): Updated: section:notes
- 2026-11-30T03:50:43.257856+00:00 (updated-by): Updated: section:notes
- 2026-11-30T04:14:35.071455+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T05:57:18.467413+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-15T12:52:44.077151+00:00 (updated-by): Updated: section:notes
- 2026-12-15T20:15:25.926941+00:00 (updated-by): Updated: section:notes
- 2026-12-19T00:50:11.596253+00:00 (updated-by): Updated: section:notes
- 2026-12-19T07:39:22.475461+00:00 (updated-by): Updated: section:notes
- 2026-12-24T08:13:00.904793+00:00 (updated-by): Updated: section:notes
- 2026-12-24T08:14:05.116759+00:00 (state-transition): State: pending → superseded
