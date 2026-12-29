---
id: ENG25
order: 13
plan: tuning-radiance-engine
state: deferred
created-at: '2026-12-28T23:38:51.519256+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P2
work: L
---

# Measure helper speed, tensor-parallel load and decode-hot expert residency

## Description

Owner request, 29 December 2026. Preserve explicit helper choices. Offer measured ordering and tail sizing where choices are unstated. Check how much routed work each tensor-parallel (TP) engine rank actually receives before designing a different split. Test whether the existing expert pager serves decode better with a measured profile.

Planning and offline counts only. No engine, layout or default change. These are separate decisions. Helper order controls remote ownership. TP boundaries divide the model's expert IDs. Residency controls which of a rank's weights are in VRAM.

## Steps

1. Inventory calibration and replay recorded counts per layer. Keep the current Qwen4 and NemoChonk splits for the reasons below.
2. Keep 25% and skip the share sweep. Widen the training recording at a Flash-Next start needed anyway. Freeze the ranking before one held-out evaluation.
3. Inspect residency from logs for all five layouts without a new start. Test decode profiles and bounded pinning only on verified spills that delay normal steps, under separate review and authorization.

## Detailed Solution & Technical Design

### What is calibrated today

Checked the production work root and the seed on 29 December. The active `live-policy-calibration.toml` contains one Flash-Next balanced record seeded 10 November under stock power. It measures live move costs and priors. It contains no complete helper service curves or full-budget route windows. The shared lab root has a lock and an archived record. Neither the helper memory cache nor a hot-first ranking measures speed.

`engines/radiance/calibration.yaml` supplies a measured 250,000 ppm fraction for `flashnext-4gpu` from the 16 December sweep on 2090.25.0. Eight-stream throughput peaked near a quarter of the tail budget. That scalar is layout-specific. It cannot rank devices. A differently named test layout need not inherit it. Check effective budgets and their provenance before comparing variants.

### Helper order and tail capacity

The native reader currently requires a head or tail placement on each group. Keep helpers opt-in. Omitting the helper list must continue to mean engine-only. Keep architecture, count, device eligibility, explicit group order, tiers, shares and stated budgets binding. Allow an explicitly requested helper set with placement unspecified to ask for measured ordering. Never infer new devices. For partial declarations preserve all stated positions and refuse contradictions. Missing or stale evidence must leave existing layouts on their current path. If a new implicit order cannot be resolved safely, request explicit placement before launch.

### Tail screen and recording decision, 29 December

**Keep the 25% share. No sweep.** RUM57 L1/L2 had the 6900 XT's longest GPU service in 144/572 and 147/572 full prose layer observations, zero on code. The devices lack a shared finish stamp. Comparing durations assumes aligned starts. Even removing the entire tail delay over the longer XTX would save only about 320 ms of 7.65 s, roughly 4% on this uncovered text. This is a helper-only ceiling.

Projecting the 317 hottest tail units back to the engine (about 20% tail budget) saved about 148 ms in that model, 1.9% on prose, zero on code and under 2 ms per eight-client round. Increasing to about 30% lost about 160 ms on prose. These estimates apply per-layer fractions from mixed end histograms to observed route totals, using the other start's marginal service fit. They cannot isolate added engine work. Shrinking would need about 767 MiB more engine slots.

Layers 3, 15, 18 and 19 account for 73% of the gap. On each, five experts carry 57–77% of tail routes in L1's cumulative histogram. The same sets take at most 0.118% of their layer's routes in each of the original eight phases. Mean tail share on those phases was at most 0.4%, versus 3.06% on one novel in the screen. Both combined prose passages came from that novel. Test wider coverage before changing capacity.

### Next recording and fixed decision rule

Use [the text list](../../../../tools/lab/radiance/eng25_texts.json) and [recorder](../../../../tools/lab/radiance/eng25_record.py). Ten independent pairs cover fiction, historical news, science, Spanish, French, German, technical documentation, English and Japanese encyclopedias and synthetic tool sessions. The news issues share a publication and subject. Historical sources and synthetic transcripts limit generalization. Austen is excluded.

Run `python3 tools/lab/radiance/eng25_record.py BOOKS` offline first. Use the listed Project Gutenberg IDs as ID.txt, CPython 3.13 documentation as stdtypes.txt and functions.txt, and HTML from the specified Wikipedia contributors' revisions as ID.html. Retain source licence information with local inputs ([Wikimedia terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use), [Python licence](https://docs.python.org/3/license.html)). Digests cover normalized UTF-8 text, article paragraphs or generated transcripts. No source texts are checked in.

Only during a needed isolated Flash-Next start with periodic rank 0 counting, after warmup and outside timed rounds, append `--record NEW_DIR --heat HISTOGRAM --port PORT`. Save the build, model, current ranking digest and owner map beside the result. Require a settled baseline and no other requests. Each raw prompt has its own first token, 12,288 uncached tokens and one output token. Require exact deltas of ten routes per input token per trunk layer. Reject incomplete sets without the complete marker. Keep training and held-out directories separate.

1. Scale each training kind to unit total over routed trunk layers. Merge the original four A phases and ten new training kinds with equal mass per kind. Keep protected layers, order and capacity fixed. Compare with the current ranking on code_A and agent_A **before** inspecting any held-out counts. Measure tail share as mean across the 44 eligible layers and as worst layer.
2. If either metric on either training control rises by more than 0.1 percentage point, use half the mass for the four original kinds and half for the ten new kinds, equally within each group. Otherwise retain equal weighting. Freeze the ranking. No further weighting.
3. Score once on the ten held-out texts and original B phases. Require lower tail share on uncovered kinds and no increase above 0.1 percentage point on code_B or agent_B for either mean or worst layer. Report all kinds. Failure retains the present ranking.
4. Only after an offline pass and separate authorization, compare one pair on two held-out long prompts plus agent and easy at eight clients. Keep the 2% throughput regression limit. Preserve capacity and quality gates. No production edit.

### Later helper calibration

Only Flash-Next currently requests helpers and its order is explicit. Defer a derived order to layouts without one.

For each eligible physical card measure service by kernel, format, width band and lane using the same routed rows and representative active-expert counts. Rotate order and repeat with the intended power, prequeue, combine, links and peers. Separate prompt, mixed and decode. Include transfer and waits once when scoring exposed cost. The current small-class service summaries give means. Verify the producer before relying on the large-lane fit mentioned in `tail_budget.h`. Pair actual completed requests with routes and timing, as in the [RUM57 traces](../../../evidence/RUM57/README.md). Do not read counters from a reused mailbox slot.

Keep a sample count, range, uncertainty, raw evidence digest and fit residuals. Bind to device identity, topology, model and ranking digests, build and kernel identities, power, lane geometry and workload. Cards of the same architecture can differ. Extend matching beyond the existing architecture-only fit keys where necessary. Use the existing calibration reader and provenance chain, publish a complete record atomically and bind the decision to measured-plan and replay identities. A speed-only change must invalidate an obsolete placement. Preserve the chosen order and effective budgets through a replay.

Try legal orders on training traffic. Put the cheapest helpers for hot work at the head and give colder work to the tail. Score each candidate on the slowest concurrent path per layer including any engine spill, then sum over steps. Keep deterministic order within measurement noise. Validate on separate traffic before suggesting any automatic order.

For a stated tail budget keep that budget subject to safe admission. Otherwise use complete matching measurements first, then the existing layout fraction, then the full derived budget. The present fit uses fixed µs plus ns per route for each architecture and the full-budget head and tail routes per layer chunk. Solve for the largest tail load no slower than the slowest head. Use the resulting fraction as a first estimate. Re-run the real owner planner at discrete feasible capacities and recount the affected experts because moving cold experts need not move a proportional share of routes. Recompute engine RAM, KV, reserve, shadow and per-format limits. A nonpositive allowance or empty helper must have an explicit refusal or safe manual resolution. Never silently remove a requested helper.

### Engine ranks, initial offline check

For each routed trunk layer sum selections in the current half-open expert ranges and add across layers. Count each global histogram once. A hot-first file contains ranks, not observations. Do not add replicated TP counters or fill an uncovered rank with zero demand. The following are projected selection counts. They do not measure simultaneous demand, bytes moved or elapsed rank time.

| Input and bounds | Rank 0 | Rank 1 | Rank 2 |
|---|---:|---:|---:|
| Qwen4 RSC58, 128/128 | 202,535,874 | 194,081,854 | — |
| Qwen4 earlier INT8 candidate, 128/128 | 177,639 | 177,241 | — |
| NemoChonk NCK22 decode, original 164/164/184 | 765,508 | 772,179 | 849,593 |
| Same decode, current 214/214/84 | 1,001,864 | 999,148 | 386,268 |
| NCK22 prefill, current | 57,995 | 57,426 | 20,939 |

**Qwen4.** RSC58 `counts/heat.after-words` (SHA-256 prefix `8ce2a313e582`, identical to final rank 0) is a cumulative 128 × 256 little-endian uint32 histogram with 40 active layers. Subtract successive snapshots after start, code, documents, chat and words. Rank 0 takes 51.97%, 51.45%, 49.44% and 49.84%, respectively, or 51.07% in the final snapshot including 15,680 startup selections. The documents delta has 49,152 fewer selections at layer 39 than at each other layer. Cause unknown. Even assigning that entire gap to either rank would put the pooled first-rank share between 51.059% and 51.072%. Keep the observed counts. This is TP1 IQ4R with helpers and mixed phases. It projects the boundaries of the two-XTX IQ8R layout but cannot qualify it. The 5 December Qwen4 start (`14b73aaba398`) has byte-identical TP2 files. Use one copy and the first 40 layers, excluding the extra layer. It is a short, older candidate. The [checked-in rank 0](../../../../layouts/radiance/heat/README.md) and the streambench 128/128 cache entry `2937f1d21411` have no second-half coverage. Exclude both from the balance decision.

**NemoChonk.** [NCK22 test H](../../../evidence/2026-12-23-nck22-heat/README.md) already estimated only 1.98% and 2.42% less slowest-rank work at four and sixteen rows. Cold prefill gained 1.81% but greedy solo lost 2.35%. Use the original global `radiance-expert-stats/1` recording `heat.json` (`df5b81f8bf83`, 20 prompts, zero dropped or unmapped) before permutation. Sum the 28 active trunk layers below 72, excluding the draft layer. Current decode route shares of 41.97/41.85/16.18% are near the expert shares of 41.80/41.80/16.41%. On RSC53's separate code, languages, long and prose `routes.bin` recordings, re-bin the ten IDs per row by the same boundaries. Rank 0 ranges from 39.97% to 42.67%, rank 1 from 41.00% to 43.04% and rank 2 from 15.92% to 16.99%. The recordings used the older split. They do not capture how new placement changes generated text.

**The barrier is per layer.** Divide each rank's share of selections by its share of expert IDs. Take the largest ratio and compare pooling first with taking that maximum separately at each active layer and then averaging. This assumes equal route cost per unit of range and ignores within-layer timing.

| Traffic | Pooled | Mean of layer maxima |
|---|---:|---:|
| Qwen4 code | 1.039 | 1.060 |
| Qwen4 documents | 1.029 | 1.047 |
| Qwen4 chat | 1.011 | 1.076 |
| Qwen4 words | 1.003 | 1.131 |
| NemoChonk prefill | 1.018 | 1.164 |
| NemoChonk decode | 1.004 | 1.090 |

**Decision.** Keep both splits. One contiguous boundary serves every layer. The Qwen4 rank 0 shares across layers correlate only 0.35 between code and documents, 0.05 between code and chat and −0.08 between code and words. The review's per-layer ordering trained on one workload and scored on another usually saves 1–2 percentage points on this proxy, ranging from a 1.3 point loss to a 3.8 point gain. NemoChonk already has test H's small estimated benefit and solo regression. No TP redesign or split trial for either model. Reconsider only with new evidence of a persistent rank delaying the layer barrier after accounting for paging, attention and collective waits.

### Decode-hot placement per model

`expert_tiered` already adjusts residency by heat. `--expert-profile` reads decode counts before plugin declaration. It can change initial residency even when the requested TP split stays fixed. `--expert-pin-top` protects a fraction of routed units by share, subject to ties, forced placement and available VRAM. Check actual pinned and nonresident counts. Do not interpret this fraction as a fraction of traffic.

First check existing production-size logs for all five layouts. Read the budget line, then verify actual per-rank placement, prefetch activity and blocked transfers on normal steps. A prefetch ring allocates space even if idle. Close fully resident cases at the observed size. Require both nonresident experts and exposed paging cost before a trial.

- Qwen4 IQ8R TP2. Correction on 29 December. The earlier full-residency example was single-card IQ4R. The 28 December ENG23 production log shows 1,048,688 shared tokens and 3.83 GiB of expert weights per rank in host memory. Idle cache space is lent to experts. [RSC53](../../completed/run-serving-configuration/RSC53.md) on 2130.1.0 found a 1.5% decode step difference with seven long requests running (25.81 vs 25.43 ms), but a cold 32K request took 10.72 vs 8.62 s. Long prompts touch most experts. A decode profile cannot be assumed to recover this prompt loss. Leave pinning off unless full-rank decode counts show meaningful avoidable misses under sustained live cache pressure. The separate helper comparison remains open.
- Glimmer and Qwen27B are dense. The recorded ENG22 starts report zero expert bytes. Exclude both.
- Flash-Next NC1 reports full budget coverage, yet the runtime reports 77.34 MiB of host weights and intermittent prefetch wakeups. The owner map assigns 21,026 units to helpers. The remaining engine plan budgets 14,426,562,560 bytes for 5,690 movable units with 5,690 slab slots, of which 32 are shadow slots. That leaves 5,658 ordinary slots. The gap of 32 units at up to 2,535,424 bytes each explains the host amount within alignment. These are engine weights displaced by shadow capacity. Wakeups alone show no critical-path cost. No pin trial on this evidence.
- NemoChonk has a reduced expert budget in the ENG22 cost run, but the final allocation differs. Check the per-rank placement and normal-step waits at the next otherwise required production-size start. No dedicated start for this check.

For Qwen4 if that evidence emerges, and for every other MoE with confirmed exposed paging, run the following per-model test after review.

Use an isolated recording start with `--expert-stats` on the exact model. Verify that the native owner binds the stats and profile settings and the actual profile digest before use. Save the global ID map, per-layer decode selections, dropped and unmapped counts and coverage across ranks. Validate against routed tokens times top-k per layer. Reject missing ranks, double counts and incompatible model, trunk, format or expert orders. Neither old Qwen4 histogram above is a decode profile. Keep training prompts separate from evaluation.

Freeze topology, helper map, split, cache, power and drafting. Compare A normal tiering, B recorded decode profile with no pinning, then C the same profile with a conservative hot set chosen offline to fit each rank's spare resident capacity. Preserve paging headroom. Check resolved expert ranges and actual cold/hot residency in each start. Compare B to A and C to B in reversed orders, including cold prefill, sustained decode at one and eight clients, a context near capacity and a change of workload. Track bytes fetched, prefetch misses, blocked steps, time per step, accepted drafts, tokens per second, TTFT, p95 latency and output hashes. Report the incremental benefit of pinning independently. Keep dynamic promotion available to the rest.

## Code Samples & Guidance



## Files

Existing surfaces to inspect before any implementation:

- `engines/radiance/components/serving/` — `xbigcherry.cpp`, `serving.cpp`, `calibration.cpp`, `tail_budget.h`, `manifest_writer.cpp`, `session.cpp` and their tests.
- `engines/radiance/components/moe-remote/worker_service_stats.h` and the helper lane completion and reporting paths.
- `engines/radiance/calibration.yaml`, `layouts/radiance/` and `tools/lab/radiance/` for existing seeds, controls and experiment definitions.
- Upstream references only — `abi/rad_expert_split.h`, `core/rank_cards.h`, `core/engine_load.cpp` and `core/place/planner.cpp`. Use the managed patch workflow for any later change.

## Validation

The offline results above come from current layout boundaries applied to recorded traffic. Review their provenance and recalculate the counts before a card trial. No new card measurement was made for this plan.

For future implementation, cover explicit and omitted order, mixed constraints, identical architecture, stale records, missing fits, nonpositive allowance, incompatible formats, memory limits, changed profile digest and exact replay. Compare predicted versus actual slowest-card time on held-out windows. Check per-rank route conservation, synthetic concentrated demand and replicated counters.

Before any timed comparison, freeze candidate, workloads, stop rules and quality margins. Use a common build and power, counterbalanced starts, zero-cached cold prompts and paired intervals across held-out requests. Require the target gain to exceed baseline repeat noise and check both prompt and decode regressions. Score both arms against a common neutral KL reference, including stock repeat, top-1 agreement and paired block uncertainty. Reject unexplained quality loss, paging stalls or lower capacity. Keep production decisions separate.

## Effort & Risk

The largest risks are fitting on partial rank counts, confusing helper and engine IDs, transferring a profile between model revisions and reducing paging flexibility after a traffic shift. Keep trials isolated and revert to the unchanged control on a refusal.

## Standards



## Acceptance Criteria

1. The calibration inventory distinguishes stored evidence, fallback fractions and missing measurements. Existing explicit orders and budgets retain authority, and derived choices can be reproduced or safely refused.
2. Each TP assessment records the source, split, coverage, phase and workload limits. A changed split requires a repeatable critical-path gain beyond noise with capacity and quality preserved. Document a hold when unsupported.
3. Record all five residency decisions. Close fully resident cases at their observed size. Only models with confirmed paging delays need a profile result or documented blocker. Separate pinning gains from profile gains. Leave inconclusive settings off.
4. Record evidence and decisions in the plan. Any successful candidate goes to a test layout for review. Only the owner promotes production changes.

## Notes

29 December. Owner paused layout work after the recorder, text list and scoring rule were prepared. No new routes collected. Resume with owner agreement during an otherwise necessary Flash-Next start.

## Change Log

- 2026-12-28T23:38:51.519256+00:00 (created-by): Created by agent
- 2026-12-28T23:40:36.924110+00:00 (updated-by): Updated: section:detailed_solution

## Reviews

- RV9889
- 2026-12-28T23:44:39.892692+00:00 (updated-by): Updated: order=5, section:steps, section:detailed_solution, section:acceptance_criteria
- RV9890
- 2026-12-28T23:55:22.488540+00:00 (updated-by): Updated: section:steps, section:detailed_solution
- 2026-12-28T23:55:54.081487+00:00 (updated-by): Updated: section:detailed_solution
- RV9891
- 2026-12-29T00:04:36.387696+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-29T01:02:14.306103+00:00 (updated-by): Updated: section:notes
- 2026-12-29T01:02:14.470207+00:00 (state-transition): State: pending → deferred
- 2026-12-29T10:24:21.928765+00:00 (updated-by): Updated: order=13
