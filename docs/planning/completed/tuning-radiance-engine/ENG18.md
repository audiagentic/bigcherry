---
id: ENG18
order: 0
plan: tuning-radiance-engine
state: completed
created-at: '2026-12-08T22:52:24.721438+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P1
---

# Drop our code where Radiance 2.12 does the same job, and two cache tests

## Description

The survey of upstream's options is done: all 204 options of 2.12 have a verdict in the table below. Two things follow from it. Three of our patches may no longer be needed, and two cache questions still need a run on the cards. Drafting options moved to ENG22.

## Steps

1. rad0036_prefill_governor with components/scheduling/bc_prefill_governor.h. Upstream's candidates are busy-prefill-chunk and prefill-interleave. Two configs set the governor, qwen27b-tp3-long-q8 and qwen27b-tp3-long-q8-bf16; the survey table names only the second. Run qwen27b-tp3-long-q8 with a long prompt joining four replies, governor against upstream settings, order A B B A. Delete the patch, the header and both config lines if the longest and p95 gap, the long prompt's first token and total tok/s are inside the repeat spread.
2. rad0055_step_phase_trace with rum09_phase_timeline.py (diagnostic build only). Card-free first: list what each reports per card. Upstream's profile-ops lacks the per-card step phases. VTP36 needs the waits per card, so decide this after VTP36 step 2, and delete it only if that step did not need it.
3. rad0095_stream_keepalive (experiment only, never tested). Card-free: check whether a managed start sends its replies through upstream's front, which has keepalive comments. If it does, delete ours. If it does not, record that and ask whether anyone needs it.
4. Qwen4 two-card IQ4R, cache filled for real: 393,216 tokens x 4 sessions, then 1,048,576 x 2, against 65,536 x 4. Record tokens held, reuse on return, decode ms per step and faults.
5. 27B three-card long config: fill the KV cache until sessions are evicted to host memory, then return to the oldest. Record what is restored, time to first token against a recompute, and that the reply matches a run without eviction. Use the cache behaviour merged in #3508.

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

Smallest disproving test per deletion: for the governor, one A B pair of the joining long prompt; if upstream's settings lose by more than the repeat spread the patch stays and the figure is recorded. For the two others, reading the code is enough. Cache tests: one lease per start, needle or fixed-reply check after each return.

## Effort & Risk



## Standards



## Acceptance Criteria

Each of the three patches is deleted, or kept with the measurement or code reference that shows why. The Qwen4 full-cache fill and the 27B eviction and restore are recorded with figures and no wrong reply. No config gets slower beyond the repeat spread.

## Notes

2026-12-09 Stage 1 (served release bc-radiance-2060.8.1, pinned Radiance v2.6.0): depth 3 bf16_i8 remains production. Depth 7 chain improves isolated decode (~152 to ~189 median tok/s) but eight-stream throughput drops (~652 to ~393 tok/s); gates max-lanes=4 (~385) and min-accept=2 (~330) worsen it. draft-short-from=2 (~626 eight-stream) is promising but below the observed baseline and lacks guaranteed concurrent token parity. Depth 13/15 trees are functional without code when existing libr3d is added and KV switches to bf16 or i8; bf16 cuts KV capacity (940,672 to ~715k tokens) and i8 fails isolated token parity. Native production bf16_i8 lacks both-architecture tree-attention rows, and the default kernel list lacks gfx1100 GDN tree. No code or production config change was justified; Stage 2 remains pending. Full commands, graph proof, results and verdict: docs/evidence/2026-12-09-eng18-drafting/README.md.

2026-12-09 supplemental Stage 1 confirmation: repeated eight-stream throughput 674.121 tok/s at depth3 versus 626.865 tok/s at depth7+draft-short-from2; candidate concurrent token parity 6/8. A separate 26007-token prompt generated 40 identical greedy tokens at 157.28 versus 214.33 tok/s, but candidate TTFT worsened. For the 13-node bf16 tree at eight streams, default 598.536, draft-short-from1 627.659, draft-max-lanes4 364.598, draft-min-accept2 378.83 tok/s; no combination beat both production and matched bf16 three-token control without losses. The settings-only gates were therefore not promoted. Stage 2 remains pending.

2026-12-09 ENG18 Stage 2 verified on the installed release(Radiance 2.6.0 source): source/default/effective verdicts and GPU evidence at docs/evidence/2026-12-09-eng18-memory/README.md; all 15 cache/checkpoint/prefill arms completed in independent queued leases, including repeat controls. The upstream prefix tier is already active; BigCherry overlap remains a distinct policy on the same tier, early publication and the admission governor are separate upstream gaps; no code deletion is justified. Qwen TP row splitting/shard attention unsupported; state-f16 changes 2/4 isolated outputs; checkpoint bf16/tip-only save pinned host RAM but degrade eight-stream throughput and/or branch retention. Span2 improves cold prefill against the matched 8192-batch control but reduces KV capacity by 8.7% and degrades eight-stream decode against production. Busy-prefill-chunk1024 caps 18 mixed chunks and helps decoding beside a cold long prompt, but its repeat eight-stream decode falls from ~635 to 597.82 tok/s with parity 6/8. Copy-all ABBA at low pressure improves the decode step from ~39.8 to 36.8-37.0 ms, with 651-684 vs ~635 tok/s eight-stream decode; it does not prove overlap code redundant under long-session eviction and restores. The depth3 vs depth7/four-row-shortening ABBA at 2/4/8 streams found +1.12/+0.69/+0.76% only, with baseline concurrent-output noise, so does not reproduce Stage 1's eight-stream loss and cannot justify promotion. No production config or source changed, and no serving canary was triggered. Next: only if prioritized, full 262K and high-pressure restore A/B, in-flight early-publication proof, and explicitly funded TTL/durable restart validation.

2026-12-19 transfer from ENG02 into stage 3 (Flash-Next draft depth): same-prompt multi-seed arms at 1, 6 and 8 streams, decode and prefill reported separately, per-position acceptance, live policy state recorded (not gating), no default change without a paired win and no prefill, TTFT, multistream or quality regression (quality: RAD08 and the coding-task set).

2026-12-22 [Radiance roster review](../../../evidence/2026-12-22-radiance-feature-review/README.md). Use the ranked queue in this folder’s README. First cache test is Qwen4 TP2 IQ4R actual fills at 393216 × 4 then 1048576 × 2 against 65536 × 4. Next test Qwen27 long pressure and restore in Stage 2 with RSC31. First throughput follow-up is to consume GLM10 pipeline controls, then Stage 3 Flash-Next at 1/6/8 with ENG21 attribution. Keep NCK13 quality independent. Reuse completed arms and native diagnostics before requesting leased repeats.

2026-12-22 (AEDT) carried from MRC08 at its completion, as possible later work: benchmark depth and warm-cache matrices; hardware class, effective profile or cohort and drafter identity in the exported summary for matched comparisons.

2026-12-22 (AEDT) queue entry, from RUM51 (dropped): bit-preserving W4 row GEMV block ideas (tile-fast grid without per-block division, K-round specialisation, staging concurrent with lookup, separate gate/up and down geometry, register-resident short-K down). Text in completed/patching-radiance-upstream/RUM51.md. Unranked; take only if a measurement points at the W4 GEMV.

2026-12-23 (AEDT) narrowed, lead's decision; owner bigcherry-4. Removed, with the reason:
- Stage 1 (27B drafting), and the drafting parts of stage 3 (Flash-Next, including the ENG02 transfer above) and stage 4 (Qwen4): ENG22 owns drafting for every model.
- Settings candidates of stage 2 other than the restore test: measured on 2.6.0 with a verdict each, none better than production.
- Stage 3 options outside drafting (static placement from a profile, disaggregated prefill): the table records no use now, or a use only if live moves are removed, which is RUM57's decision.
- rad0084 step-time histogram, and rad0101 against upstream's expert-split: not among the three deletions chosen. Their table rows stay as the record.
- Flash-Next i8 against bf16_i8 with equal session slots, from the folder's test queue: moved to RUM66 as its third check.
- Ideas carried from MRC08 (depth and warm-cache matrices, exported cohort identity) and RUM51 (W4 GEMV block ideas): unranked and without a measurement asking for them. The text above keeps them; nobody owns them.

2026-12-27, closed.

- rad0036 (prompt governor) stays: production `qwen27b-tp3-long-q8` uses it, and stage 2 found no upstream equal. The comparison with upstream's `prefill-interleave` was not run.
- rad0055 (step phases) stays: it is in the diagnostic build only, and upstream does not report the phases of a step for each card.
- rad0095 (keepalive) is archived; replies go through upstream's front, which has its own.
- The two full-cache runs are dropped, not passed. Neither was run on its layout. Nearby evidence: Qwen4 with 944,128 of 947,721 tokens found again on the parked build of RSC60, the 27B swap test with a full RAM cache (RSC38), and 15,984 verified blocks on `flashnext-r9700` (RSC61).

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
- 2026-12-22T23:46:59.085419+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-22T23:46:59.181011+00:00 (updated-by): Updated: section:notes
- 2026-12-27T12:20:51.798169+00:00 (state-transition): State: pending → completed
