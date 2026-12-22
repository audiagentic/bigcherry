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

### Upstream 2.12 server options against our code (2026-12-22 (AEDT), card-free)

Read from the 2.12 upstream copy (45bdf760: core and docs; architecture plugins not read) and the 2.12 bump branch at 319c31c1c. All 204 options are covered. Nothing was run, so every "replaces" is a candidate that needs its A/B before anything is deleted. Line counts are the package's Python or the named files. Options that stand for bc-serve, fleet, memory sizing, manifest and power duties are RSC38's and are not repeated.

| Upstream option(s) | Verdict | Our code, or what it adds |
| --- | --- | --- |
| `busy-prefill-chunk`, `prefill-interleave`, `sched-max-wait-ms`, `preempt-wait-ms` (2.12 no longer has the older tuning flags: "tuned defaults") | **replaces (candidate)** | `rad0036_prefill_governor` (95) and `components/scheduling/bc_prefill_governor.h` (115), in the production recipe; one config sets it (`qwen27b-tp3-long-q8-bf16`). Test: that config under load, governor on against off |
| `profile-ops`, `diagnose*` | **replaces (candidate)** | `rad0055_step_phase_trace` (503, diagnostic source only) and `tools/lab/radiance/rum09_phase_timeline.py`. Loses the per-rank step phases; keep if the losses listed in RUM60 need them |
| fleet `scheduler.keepalive` (SSE comments while a request waits; `core/server/front.cpp`) | **replaces in part** | `rad0095_stream_keepalive` (181, untested, experiment only). Upstream sends comments, ours Anthropic `ping` events; whether the managed start goes through the upstream front was not checked |
| `expert-profile`, `expert-pin-top`, `deterministic`, `copyless-residents` | **replaces, only if live moves are removed (RUM57)** | static placement from a profile instead of the live policy and calibration (about 1,845 lines and 1,372 of tests) |
| `diagnose*`, `autodiagnose` | **replaces in part** | per-window lab drivers for decode by category, concurrency and prefill sweeps. Not Gate E, which goes through HTTP |
| metrics only (`decode_step_seconds_best`/`_recent`, `engine_steps_*`; no option) | replaces in part | `rad0084_step_time_histogram` (83, untested) feeds `tools/bigcherry/bench/reuse.py`; upstream has no distribution |
| `expert-split` | no replacement yet | `rad0101_qwen4_whole_expert_split` opts the Qwen4 plugin into this same option; whether 2.12's plugin does it natively was not checked |
| `expert-stats` | adds nothing | `rad0043` corrects it; `rad0010`, `rad0044`, `rad0106` record what it does not |
| `draft-suffix*` | adds | suffix proposals on a serial head (NCK18 asks for this) |
| `draft-depth*`, `draft-coupling`, `draft-verify`, `draft-min-accept`, `draft-max-lanes`, `draft-short-from`, `draft-window`, `draft-depth0`, `draft-probe*`, `draft-hybrid*`, `draft-expert-placement`, `num-speculative-tokens`, `spec-ngram*` | adds or already set | tuning, no code of ours to remove |
| `prefix-cache-save`, `prefix-cache-ttl-stop` (new in 2.12) | adds | a cache kept across restarts; idle unload once it expires (fleet, RSC38) |
| `prefill-tail-64` (new in 2.12), `prefill-tail-snapshot`, `prefill-span*`, `checkpoint-*`, `prefix-resume`, `no-prefix-cache`, `prefix-cache-mib`, `prefix-cache-ttl` | adds or already set | stage 2 verdicts stand |
| `weights-disk-tier`, `ngram-placement`, `embedding-placement`, `vision-tower-placement`, `placement`, `gpu-memory-mib`, `gpu-headroom-mib`, `host-pool-mib`, `host-headroom-mib`, `kv-host-tokens` | adds or already set | `rad0092_selected_load` is a different thing from the disk tier |
| `shard-trunk`, `shard-attn`, `tp-attn-split`, `tp`, `tp-wire`, `tp-wire-min-kb`, `p2p`, `weight-prefetch` | adds or already set | `wht6` is lossy and rejected; uneven splits stay ours (`rad0018`, `rad0019`, `rad0120`, `rad0125`) |
| `dspark-walk`, `draft-model` | no use | DeepSeek is deferred; `draft-model` is not implemented upstream |
| `prefill-model`, `handoff-pool-mib`, `handoff-p2p-mib`, `handoff-min-tokens`, `handoff-mixed-quant` | no use now | disaggregated prefill between two engines |
| `lora*`, `max-loras`, `max-lora-rank`, `edit-lora` (new in 2.12), `control-vector*` | no use | we serve no adapters |
| `image-*`, `video-*`, `voice-dir`, `aligner`, `mm-max-patches`, `max-source-pixels`, `documents`, `document-*` | no use | media input defaults |
| `temp`, `top-k`, `top-p`, `min-p`, `typical-p`, `presence-penalty`, `frequency-penalty`, `repetition-penalty`, `repeat-last-n`, `dry-*`, `xtc-*`, `reasoning-*`, `thinking-token-budget`, `generation-config`, `override-chat-template`, `chat-template-kwargs`, `keep-token`, `default-max-tokens` | no use | request defaults, a config matter |
| `host`, `port`, `api-key*`, `allow-host`, `trusted-proxy`, `served-model-name`, `http-threads`, `read-timeout`, `write-timeout`, `keep-alive-timeout`, `max-body-mib`, `retry-after`, `no-cors`, `max-n`, `max-queued-requests`, `max-tokens-cap`, `max-stop-*` | already set or no use | server front |
| `model`, `download-dir`, `model-revision`, `radiance-home`, `kernels`, `max-num-batched-tokens`, `max-num-seqs`, `max-model-len`, `rope-scaling`, `kv-cache-dtype`, `state-cache-dtype`, `weight-sidecar` | already set or no use | basic model settings |
| `kld-*`, `calib-*`, `debug-*`, `live`, `proceed-with-incompatible-configuration` | already used or no use | quality, calibration and debugging modes |

Aside, needing no upstream feature: `rad0105_candidate_recall` (92, plus `tools/lab/radiance/candidate_recall.py`) serves ENG13, ENG14 and ENG17, of which ENG13 and ENG14 are deprecated.

Top three to delete code: `rad0036` with its governor header; `rad0055` with its timeline script; `rad0095`.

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
- 2026-12-22T05:56:19.361544+00:00 (updated-by): Updated: section:detailed_solution
