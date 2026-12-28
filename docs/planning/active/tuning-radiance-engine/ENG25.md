---
id: ENG25
order: 0
plan: tuning-radiance-engine
state: pending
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

1. Inventory calibration and replay recorded counts. Initial results below. Keep the current TP splits.
2. Collect missing full-budget helper timings and validate a speed-based order and tail estimate offline. Check the admission and replay contract before a serving trial.
3. Record current per-model decode counts, beginning with Qwen4. Compare profile-only placement and a bounded pin trial against normal tiering with the split frozen.
4. Only investigate a new TP boundary if matched traces show persistent exposed rank time beyond repeat noise. Take each candidate through independent review and a separate measurement window.

## Detailed Solution & Technical Design

### What is calibrated today

Checked the production work root and the seed on 29 December. The active `live-policy-calibration.toml` contains one Flash-Next balanced record seeded 10 November under stock power. It measures live move costs and priors. It contains no complete helper service curves or full-budget route windows. The shared lab root has a lock and an archived record. Neither the helper memory cache nor a hot-first ranking measures speed.

`engines/radiance/calibration.yaml` supplies a measured 250,000 ppm fraction for `flashnext-4gpu` from the 16 December sweep on 2090.25.0. Eight-stream throughput peaked near a quarter of the tail budget. That scalar is layout-specific. It cannot rank devices. A differently named test layout need not inherit it. Check effective budgets and their provenance before comparing variants.

### Helper order and tail capacity

The native reader currently requires a head or tail placement on each group. Keep helpers opt-in. Omitting the helper list must continue to mean engine-only. Keep architecture, count, device eligibility, explicit group order, tiers, shares and stated budgets binding. Allow an explicitly requested helper set with placement unspecified to ask for measured ordering. Never infer new devices. For partial declarations preserve all stated positions and refuse contradictions. Missing or stale evidence must leave existing layouts on their current path. If a new implicit order cannot be resolved safely, request explicit placement before launch.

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

**Decision.** No persistent count imbalance here warrants reordering. The smaller R9700 range is deliberate. Equal counts need not give equal service. Collect matched per-step routes and rank-ready timestamps, local projection time, paging, link waits, dense work, attention and collective arrival separately. Evaluate the maximum per step, not the maximum of averages. If one rank repeatedly delays the barrier beyond stock repeat spread, test the nearest legal contiguous boundary changes offline first. Respect `rad_expert_split` granularity, full coverage, physical rank order, memory and the attention split. Only propose a layout experiment if held-out traffic predicts a net gain after those costs. Leave any noncontiguous permutation to separate review.

### Decode-hot placement per model

`expert_tiered` already adjusts residency by heat. `--expert-profile` reads decode counts before plugin declaration. It can change initial residency even when the requested TP split stays fixed. `--expert-pin-top` protects a fraction of routed units by share, subject to ties, forced placement and available VRAM. Check actual pinned and nonresident counts. Do not interpret this fraction as a fraction of traffic.

Start with Qwen4 IQ8R TP2. For every other MoE layout inspect actual per-rank expert residency at the serving KV limit and under load. Include NemoChonk and any other layout with experts in host RAM, including helper layouts where the engine spills. Separate reserved shadow slots, mapped weights and host n-grams from demand misses. Skip a pin trial where all active experts stay resident.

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
3. Qwen4 and every confirmed spilling MoE have a per-model profile result or documented blocker. Report profile-only and pinning effects separately. Leave losing or inconclusive settings off.
4. Record evidence and decisions in the plan. Any successful candidate goes to a test layout for review. Only the owner promotes production changes.

## Notes



## Change Log

- 2026-12-28T23:38:51.519256+00:00 (created-by): Created by agent
- 2026-12-28T23:40:36.924110+00:00 (updated-by): Updated: section:detailed_solution
