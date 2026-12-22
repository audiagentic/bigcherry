---
id: ENG18
order: 0
plan: tuning-radiance-engine
state: pending
created-at: '2026-12-08T22:52:24.721438+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P1
---

# Use what Radiance 2.6.0 already provides: close the unused-feature gaps

## Description

Radiance 2.6.0 has 174 server options; our configurations set 21. Several unused ones cover work we planned to build ourselves. For each gap decide: nothing needed (our setting or our own feature already covers it), a settings change, or code. Prefer settings; write code only where a measurement shows a gain that settings cannot give. Owner, 2026-12-09: find the gaps, plan, GPT does detailed design and implementation, and see whether anything is needed at all.

Survey (config files only so far; the effective launch arguments still have to be checked, and defaults may already be on):

Stage 1, drafting on the served dense 27B (drafter is DFlash2): tree drafting (num-speculative-tokens above 7, up to 15; upstream measured a 7 chain 71.1 tok/s against a 13-node tree 87.4 on one R9700; we run 3), draft-min-accept, draft-max-lanes, draft-short-from, draft-window adaptive with draft-depth0.

Stage 2, memory and long sessions on the 27B: prefix-cache-mib/save/ttl against our own RAM cache, state-cache-dtype f16, checkpoint-policy/dtype/dir, tp-attn-split rows, shard-attn, long-prefill-token-threshold, prefill-span, prefill-room-gate, busy-prefill-chunk.

Stage 3, Flash-Next and other MoE: draft-depth adaptive and draft-depth-load, draft-suffix, draft-hybrid, draft-expert-placement, expert-stats/profile/pin-top, CPU tail, kv-resident streaming, disaggregated prefill.

Stage 4, Qwen4: which of ENG13 tree width, ENG15 adaptive confidence and ENG17 drafter work is already covered upstream. Upstream has no tree form for qwen4exp.

## Steps

1. Per stage, GPT writes the design: effective current argv, each option's upstream behaviour and preconditions (silent fallbacks named), whether our patches or components duplicate or block it, verdict none/settings/code.
2. Measure candidates on the served layout: several prompts, one and several streams, decode and prefill/TTFT separately, output compared; confirm from the graph or counters that the feature actually engaged.
3. Implement what measures better with no regression; delete our code that an upstream feature replaces.
4. Review after each stage before starting the next.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Per stage an evidence page with the verdict table and measurements; any settings change passes the serving canary and Gate E.

## Effort & Risk



## Standards



## Acceptance Criteria

Every option listed has a recorded verdict; accepted changes show a gain with no regression; engagement is proven, not assumed.

## Notes

2026-12-09 Stage 1 (served release bc-radiance-2060.8.1, pinned Radiance v2.6.0): depth 3 bf16_i8 remains production. Depth 7 chain improves isolated decode (~152 to ~189 median tok/s) but eight-stream throughput drops (~652 to ~393 tok/s); gates max-lanes=4 (~385) and min-accept=2 (~330) worsen it. draft-short-from=2 (~626 eight-stream) is promising but below the observed baseline and lacks guaranteed concurrent token parity. Depth 13/15 trees are functional without code when existing libr3d is added and KV switches to bf16 or i8; bf16 cuts KV capacity (940,672 to ~715k tokens) and i8 fails isolated token parity. Native production bf16_i8 lacks both-architecture tree-attention rows, and the default kernel list lacks gfx1100 GDN tree. No code or production config change was justified; Stage 2 remains pending. Full commands, graph proof, results and verdict: docs/evidence/2026-12-09-eng18-drafting/README.md.

2026-12-09 supplemental Stage 1 confirmation: repeated eight-stream throughput 674.121 tok/s at depth3 versus 626.865 tok/s at depth7+draft-short-from2; candidate concurrent token parity 6/8. A separate 26007-token prompt generated 40 identical greedy tokens at 157.28 versus 214.33 tok/s, but candidate TTFT worsened. For the 13-node bf16 tree at eight streams, default 598.536, draft-short-from1 627.659, draft-max-lanes4 364.598, draft-min-accept2 378.83 tok/s; no combination beat both production and matched bf16 three-token control without losses. The settings-only gates were therefore not promoted. Stage 2 remains pending.

2026-12-09 ENG18 Stage 2 verified on the installed release(Radiance 2.6.0 source): source/default/effective verdicts and GPU evidence at docs/evidence/2026-12-09-eng18-memory/README.md; all 15 cache/checkpoint/prefill arms completed in independent queued leases, including repeat controls. The upstream prefix tier is already active; BigCherry overlap remains a distinct policy on the same tier, early publication and the admission governor are separate upstream gaps; no code deletion is justified. Qwen TP row splitting/shard attention unsupported; state-f16 changes 2/4 isolated outputs; checkpoint bf16/tip-only save pinned host RAM but degrade eight-stream throughput and/or branch retention. Span2 improves cold prefill against the matched 8192-batch control but reduces KV capacity by 8.7% and degrades eight-stream decode against production. Busy-prefill-chunk1024 caps 18 mixed chunks and helps decoding beside a cold long prompt, but its repeat eight-stream decode falls from ~635 to 597.82 tok/s with parity 6/8. Copy-all ABBA at low pressure improves the decode step from ~39.8 to 36.8-37.0 ms, with 651-684 vs ~635 tok/s eight-stream decode; it does not prove overlap code redundant under long-session eviction and restores. The depth3 vs depth7/four-row-shortening ABBA at 2/4/8 streams found +1.12/+0.69/+0.76% only, with baseline concurrent-output noise, so does not reproduce Stage 1's eight-stream loss and cannot justify promotion. No production config or source changed, and no serving canary was triggered. Next: only if prioritized, full 262K and high-pressure restore A/B, in-flight early-publication proof, and explicitly funded TTL/durable restart validation.

2026-12-19 transfer from ENG02 into stage 3 (Flash-Next draft depth): same-prompt multi-seed arms at 1, 6 and 8 streams, decode and prefill reported separately, per-position acceptance, live policy state recorded (not gating), no default change without a paired win and no prefill, TTFT, multistream or quality regression (quality: RAD08 and the coding-task set).

2026-12-22 [Radiance roster review](../../../evidence/2026-12-22-radiance-feature-review/README.md). Use the ranked queue in this folder’s README. First cache test is Qwen4 TP2 IQ4R actual fills at 393216 × 4 then 1048576 × 2 against 65536 × 4. Next test Qwen27 long pressure and restore in Stage 2 with RSC31. First throughput follow-up is to consume GLM10 pipeline controls, then Stage 3 Flash-Next at 1/6/8 with ENG21 attribution. Keep NCK13 quality independent. Reuse completed arms and native diagnostics before requesting leased repeats.

2026-12-22 (AEDT) carried from MRC08 at its completion, as possible later work: benchmark depth and warm-cache matrices; hardware class, effective profile or cohort and drafter identity in the exported summary for matched comparisons.

2026-12-22 (AEDT) queue entry, from RUM51 (dropped): bit-preserving W4 row GEMV block ideas (tile-fast grid without per-block division, K-round specialisation, staging concurrent with lookup, separate gate/up and down geometry, register-resident short-K down). Text in completed/patching-radiance-upstream/RUM51.md. Unranked; take only if a measurement points at the W4 GEMV.

## Change Log

- 2026-12-08T22:52:24.721438+00:00 (created-by): Created by agent
- 2026-12-08T22:52:37.752747+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria

## Reviews

- RV9829
- 2026-12-08T23:17:19.470698+00:00 (updated-by): Updated: section:notes
- 2026-12-08T23:24:03.391607+00:00 (updated-by): Updated: section:notes
- RV9830
- 2026-12-09T00:26:25.365007+00:00 (updated-by): Updated: section:notes
- 2026-12-09T00:26:45.081547+00:00 (updated-by): Updated: section:notes
- 2026-12-09T00:27:13.884493+00:00 (updated-by): Updated: section:notes
- 2026-12-09T00:28:19.611112+00:00 (updated-by): Updated: section:notes
- 2026-12-09T00:29:07.139838+00:00 (updated-by): Updated: section:notes
- 2026-12-19T07:39:27.805032+00:00 (updated-by): Updated: section:notes
- RV9858
- 2026-12-21T23:00:21.443795+00:00 (updated-by): Updated: section:notes
- 2026-12-22T00:21:50.691675+00:00 (updated-by): Updated: section:notes
- 2026-12-22T02:20:40.841573+00:00 (updated-by): Updated: section:notes
