---
id: ENG37
order: 44
plan: tuning-radiance-engine
state: in_progress
created-at: '2026-12-30T21:38:10.799819+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P2
---

# 8. Qualify integrated experts on Hy4.1 and decide rollout

## Description

After ENG36. Coordinate with [HY01](../run-hy41/HY01.md). Preserve the best dedicated-helper lab build. Its 1M INT8 single-client retrieval took 1,579 seconds to first token. Short writing and code decode were 48.61 and 64.13 tokens/s. Those figures guide reproduction and must be remeasured on matching builds.

## Steps

1. [ ] Port only the model adapter and missing device rows. Check W4A8 packed signed codes, E4M3 activations, per-row scales, shared latent projections, indexed MLA, rotary and sliding state, RAM Engram lookup, DFly2.1 page selection and rank/vocabulary spans. Compare intermediate tensors and acceptance with the original BF16 Engram control where feasible. Keep existing HY01 prerequisites for TP2. Separate model quantization effects from scheduling.
2. [ ] Start with 32K, drafting off. Compare the dedicated-helper control, conventional whole-expert control and integrated executor. Try one R9700 attention owner first, then independent dense TP2 and TP3. Compare the drafter locally before splitting compatible layers. Refuse invalid head or vocabulary partitions. Check all ranks report the same checkpoint page lists.
3. [ ] Account for 71.35 GiB of routed experts. Dedicated helpers previously held 60.87 GiB before any dense allocation. Measure the actual deficit after co-location. Test bounded RAM misses and a separate R9700 expert pool. Keep Engram in RAM, weights as resident as possible, host KV off for the matched arm, INT8 KV and measured headroom. Log host swap, process swap and additional pinned copies. Halt on memory pressure.
   - [x] Capacity pilot (RV9914). On the 168/172/172 per-card layout, price actual overflow after returning unused KV to weights. Cap only spare donor slots at 512 MiB per spilling rank, preserving the safety reserve and all mandatory copies. Compare against uncapped reservations, pressure and correctness at 32K and 1M. Check swap headroom, direct reclaim, pool depletion and rate before extending the test.
   - [ ] If bounded placement holds, inspect local expert dispatch, host transfers and synchronization separately. Measure per-rank active expert hits, donor churn and bytes on each link before changing the split, prequeue or same-device paths. Require matching answers and a gain outside run spread.
   - [x] If 512 MiB refuses pool moves, retest with 1,536 MiB. Measure the warm loan against the same workload with KV borrowing disabled. That isolates expert pressure while leaving attention short. Compare 128/192/192 with 168/172/172 if rank zero becomes the bottleneck. Verify both XTX kernel variants against the scalar reference before inference.
   - [x] Recheck the 128/192/192 pressure gain with identical forced tokens. Three trials each with 1, 4 and 8 clients reproduced the same 39 token sequences on both splits under both lending policies. The large pressure gain did not survive. At 8 clients with borrowing disabled the shifted arm was slower, so skip the intermediate fixed partition.
   - [ ] Probe a reversible switch between these partitions. Preload only the overlapping bands as extra copies and keep exactly one compute owner per expert. Test a position boundary, then drive all ranks with the same aggregate held KV bytes in the batch. Check cross-boundary recall, changes in route counts, free answers, memory, throughput and the cost of sorting a second time. Explain changed logits against the 168/172/172 reference before accepting a new partition. Compare 144/184/184 as a compromise only if the pressure effect survives. Hold the 1,536 MiB limit and the KV, batch and Engram settings fixed. Model the switch from borrowed KV to resident KV during real prompt growth and measure recall stalls.
   - [ ] Price prefill staging on each rank after the KV refund. Count actual staged bytes, mover misses, collective waits and request wall time against direct reads. Verify that the hot owner of a local expert consumes the device pointer without a host round trip. Leave multi-rank next-layer prefetch off until an isolated trial covers the dispatch cost.
4. [ ] Scale through 128K, 256K, 512K and 1,048,576 total tokens. Repeat cold 1,048,570 plus six retrieval with keys at several depths and a separate near-limit sustained decode. Save and restore exact prefixes, then switch away and back under pressure. At 4 and 8 clients verify the pool is shared, use unequal lengths and equal shares, and record admission beyond capacity. Do not infer eight full sessions from one pool.
5. [ ] Compare 512 and 1,024 prompt chunks, depth two and the best proven settings with lookup ablated. Rerun Qwen4, Flash-Next, Hy4.1 and existing serving regressions. Document settings, supported formats, measured limits and explicit fallback per model. Rehearse reverting the layout and runtime, including persisted caches. Use Gate E on the release candidate before any owner-approved default change.

- [x] Fourth-card follow-up. Keep the single in-process worker as the control. Prequeue bounded device waits, split simultaneous routes into disjoint lanes and overlap each lane with the primary. Verify no stale publications, test changing pressure and both gather maps, and time unsplit and split policies at 1, 4 and 8 clients. Record actual split counts, primary wait and accuracy separately. Keep helper processes and drafting off for this comparison.

- [x] Spread the 6900 XT bank over all three owners. Compare route returns with weighted local pre-summing and with the R9700-only control at 1, 4 and 8 clients. Check both gather maps, pressure changes, route and return counts, first-token and decode rates, answer drift and host demand. Reuse one layout and keep the lab policy separate.

- [x] Profile both XTXs during fresh 1/4/8-client groups and isolated decode. Compare the best 24-per-rank pre-sum queue against a larger bank and pin the XTX complement with the same training order. Check actual residency, transfer counters, quality, RAM, movement and synchronization. Trial compatible prefetch, staging, draft and scheduling controls with matched settings. Record unsupported combinations separately.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

tools/lab/hy41, docs/evidence/2026-12-30-hy41-helpers, engines/radiance/components/{moe-remote,kv-cache,serving}, managed Hy4.1 graph hooks, layouts/radiance/test, HY01, RSC56, RUM57 and ENG29 inventory.

## Validation

Use ENG29 comparisons and HY01 quality, capacity and restore gates. Include the same 128-token writing and code tests at 1, 4 and 8 clients, three independent trials per group. Verify active kernels on every GPU and record failures by capacity rung. Include both short-context and near-full rates, time to first token and long decode stability. Never present a six-token answer as a long throughput run.

## Effort & Risk



## Standards



## Acceptance Criteria

Publish the supported-layout matrix, feature evidence, trade-offs, remaining blockers and tested rollback. Keep the existing winner wherever the new topology loses. No release recommendation until sustained correctness, safe memory limits, operational parity and a repeatable benefit are all demonstrated.

## Notes

Capacity pilot before qualification. Do not infer completion of ENG33 to ENG36. Single attention owner, two XTX ranks and a prequeued 6900 XT fit every expert at 32K with per-card budgeting. The no-helper screen was much faster at decode even with host weights. See docs/evidence/2026-12-30-integrated-hy41. Trunk only. Retain the prior dedicated helper build.

In the separate 1M reservation trial with 168/172/172, per-card budgeting and no helper, the median writing rate was 37.81 and prefill 567.08 tokens/s. Initial weights in RAM were 20.18 GiB but pools reserved 61.32 GiB. System swap writes rose by 597.84 MiB and the tighter reserve was refused. Reconcile the admission floor against the actual post-KV spill and leave the RAM guard on. No full traversal or drafting on this arm. Retain the dedicated helper winner.

31 December. [Host-pool and expert placement trials](../../../evidence/2026-12-31-hy41-host-fit/README.md). Limiting spare donor slots to 1,536 MiB per spilling rank kept initial expert residency and reduced pinned host pools by 36.63 GiB on the 1M single-owner TP3 layout. With loans enabled the 168/172/172 partition wrote 37.75 tokens/s versus 33.49 at 128/192/192. Holding KV away from the mover reversed the result (22.04 versus 29.91). Both controls use short prompts. The new partition changed the writing texts. Keep the dedicated-helper reference for now. Test identical token sequences, growth and real recall before a sustained full-cache run.

2026-12-31. [Hy4.1 lab runs](../../../evidence/2026-12-31-hy41-adaptive/README.md). With a 1M INT8 pool and RAM Engram the matched fixed TP3 direct-read control led at eight clients (121.47 aggregate tokens/s). Per-card staging fell to 105.30. The prediction gate rested all three queues and reached 121.15. DFly2.1 with rank-zero page selection, split feed-forward and explicit vocabulary spans ran at depth two. It improved one forced stream from 34.56 to 56.62 and slowed eight clients to 82.85. The single R9700 and three helpers reached 63.53 and 108.96 respectively. Do not promote a default from constrained output. A held-byte threshold crossed at about 495K tokens in one cold request. R9700 expert selection share dropped from 33% to 25%. XTX misses increased. Keep direct reads and the fixed partition for the next reference. Before trying another live threshold, eliminate or price the 60 duplicate experts per layer, compare logits and test a return below the boundary.

2026-12-31. Full growth completed in the lab with the held-byte switch and no drafting. With the retrieval key 67% into the text, 1,048,570 cold input tokens and six output tokens returned the exact key. Prefill averaged 514.21 tokens/s. The warm follow-up reused 1,046,528 of 1,047,769 tokens and generated 128 at 17.94 tokens/s. All 20 subsequent short answers passed. Minimum sampled MemAvailable was 82.11 GiB, with no process swap or system swap writes. The R9700 had just 193.5 MiB of measured VRAM headroom. The unchanged helper control still reached first token faster in the earlier full-window trial. Mixed-length long concurrency, persistence and logit comparisons remain open.

2026-12-31. New lab comparison. Keep the TP3 trunk, 1M INT8 pool and sparse attention with the R9700 as the only KV owner. Route draft FFN and vocabulary projections to the XTX pair. Measure the cost of residual communication and local logit correction, check per-card spill and try an adjusted whole-expert split. Repeat identical 1, 4 and 8 client workloads with and without unconstrained writing against TP3 drafting and the dedicated helper control. Guard exact vocabulary coverage, page ownership and draft activation. Do not select a production default from constrained text alone.

2026-12-31. [XTX draft pair results](../../../evidence/2026-12-31-hy41-draft-pair/README.md) on one engine with R9700 attention, 1,048,576 shared INT8 KV tokens and Engram in RAM. Two XTXs split the draft FFNs and vocabulary. At 168/172/172 all 40 short probes match the TP3 control, but the pair saves only 22 KiB on a matched 44-step request. At 184/164/164 the pair delivers 43.51/70.43/56.74 aggregate tok/s writing at 1/4/8 clients with five changed probes. At 168/172/172 with drafting off the engine reaches 35.88/107.77/179.50. Keep the private lab build, no production change. Full-window quality and sustained concurrency remain unverified.

2026-12-31. Test an expert-only RX 6900 XT in the same process with the three-rank 1M engine. Use held KV bytes for ownership, preserve native gather, retain a three-device control and measure 1/4/8 clients with greedy checks and transfer counts.

2026-12-31. [RX 6900 XT as a fourth expert-only card](../../../evidence/2026-12-31-hy41-fourth/README.md). The in-process worker served 8 to 96 cold expert IDs per layer as KV grew. GPU prequeue reduced mean join wait from 67.99 to 27.28 microseconds. Two streams split 734 of the first 10,240 calls without a further gain. Each mode passed 1,000 changing device batches. Across seven live arms the forced outputs matched, 19/20 short answers passed and 36/40 INT8 greedy probes matched the three-card control. Most estimated nonresident demand remained on the XTXs. Next measure repeated token IDs before trialling local sums, and investigate XTX misses. Keep the three-card control and quality gates.

2026-12-31. [Multi-rank cold expert pre-summing](../../../evidence/2026-12-31-hy41-sums/README.md). One 6900 XT bank split equally across the three owners. At floor 24 with one queue per rank, pre-summing saved 10.69% of sampled return bytes and the engine reached 35.73/110.86/185.17 writing tokens/s at 1/4/8 clients. Paired HIP graph streams recovered part of the matched split loss at eight but trailed single queues. Keep one queue per owner for further trials. All nine device checks passed. Investigate the residual nonresident expert demand on the XTXs and repeat with interleaved controls before rollout.

2026-12-31. [Hy4.1 XTX transfer trials](../../../evidence/2026-12-31-hy41-transfer/README.md). Pin the local complements and suppress step-driven swaps on both XTXs. Their combined explicit H2D dropped from 46.37 to 3.48 GiB. At 1/4/8 clients the full 6900 XT bank reached 38.12/114.32/188.08 writing tokens/s. The smaller fixed queue left 1,354 MiB spare and was within 0.3 tokens/s at every count. Keep direct reads. A ten-layer prefill lead took 43.584 seconds against 43.554 with three. Full pins on one or two initial layers did not consistently reduce first-token time. A 24-row verification path for the two-token XTX drafter reached 47.89/70.77/58.75 writing tokens/s, with 11 of 40 greedy continuations changed. Treat drafting as a single-client experiment. Check long-context pressure and mixed arrivals before any promotion.

2026-12-31. [Hy4.1 prompt execution on the 6900 XT](../../../evidence/2026-12-31-hy41-prefill/README.md). An in-process prompt channel now shares the 6900 XT weights with prequeued decode. On 24,226 uncached input tokens the 512-row control reached 559 tokens/s, larger batches alone reached 655 and fourth-card prompt work reached 694. Pinning the R9700 hot set and both XTX complements gave 699. Trading eight warmer experts per XTX per layer raised prefill to 723 but cut eight-client writing from 172 to 156 tokens/s. Keep that trade opt-in. All 144 synthetic gather cases and 6,000 decode batches passed. The next optimisation target is the cost of 84 collective calls per prompt chunk, measured separately from expert service.

2026-12-31. [Hy4.1 XTX, cache and drafter measurements](../../../evidence/2026-12-31-hy41-xtx/README.md). Grouped WMMA for signed W4A8 projection rows above eight and the four-part exact exchange cut R9700 all-reduce time including waits from 8.82 s to 1.39 s on the 8,584-token profile. The 1M setup with 4 GiB overlap reached 2,096 / 2,243 / 2,249 input and 40.10 / 121.26 / 194.76 aggregate writing tokens/s. Capped eviction restored 4,096 tokens. Standalone tests rotated all four expert roles and Qwen4 exercised both tensor and expert placements in an engine. A 6900 XT tensor rank in that model still needs an exchange library. With two proposals on the XTX pair and 80 hot experts per layer pinned on the R9700, long prefill rose from 1,470 to 1,694 tokens/s, interactive writing eased from 51.33 to 49.91 and the short checks rose from 19 to 20 out of 20. Keep full-pressure and release qualification open.

2026-12-31. [Review RV9915](../../completed/tuning-radiance-engine/reviews/ENG37/RV9915.md) incorporated in [ENG39](ENG39.md). Lock fourram4 as the throughput reference and keep the two-token TP2 projection path as a separately tested interactive option. Admission, pressure, drift and release checks remain open.

31 December. [Stock and DBlaze acceptance](../../../evidence/2026-12-31-hy41-accept/README.md) by workload supports stock depth two for interactive investigation only. Longer windows lost on normal writing and code. See [ENG39](ENG39.md) for qualification and the throughput target.

31 December 2026. [Four-device admission and pressure checks](../../../evidence/2026-12-31-hy41-locked/README.md) for ENG39. The dedicated stock profile keeps one shared 1,048,576-position INT8 pool, RAM Engram, 4 GiB of host KV and drafting off. Two fresh starts reached 1,810 long input tokens/s and 41.38, 129.49 to 129.58 and 211.70 to 211.97 aggregate writing tokens/s with one, four and eight clients. Both full-context keys passed and 4,080 tokens came back from RAM for the independent seed. At eight clients with unequal budgets totaling one million, one of eight copied the key exactly and seven changed its case. Preserve the exact checks. Keep the target in the lab pending fidelity and release qualification.

31 December 2026. [ENG39 expert parity](../../../evidence/2026-12-31-hy41-parity/README.md) supersedes the qualification claims for earlier four-device runs. Directly loaded experts had skipped the signed I4 fragment conversion. The corrected bank matched native packing on all 4,592 selected experts. A concurrent unpinned diagnostic faulted on an XTX. Keep the helper control available. Do not reuse earlier four-device throughput or draft rankings for deployment. Recheck the locked profile and drafts on healthy hardware as tracked by ENG39.

1 January 2027. [Recovery check](../../../evidence/2027-01-01-hy41-recovery/README.md) at 6e4b155fb passed eight uncached serial copies. The first four-client group hit a second GPU page fault in xtx_prompt on logical device 2, this time with fixed residency. The engine exited with code 70. Quarantine every binary with this kernel. Stop draft, pressure and throughput runs. Keep the original service unchanged. Only resume with operator approval, a fresh verified fallback and the same exact-copy gate before taking timings.

## Change Log

- 2026-12-30T21:38:10.799819+00:00 (created-by): Created by agent
- 2026-12-30T22:53:52.588398+00:00 (updated-by): Updated: section:notes
- 2026-12-30T23:20:31.810306+00:00 (updated-by): Updated: section:notes

## Reviews

- RV9914
- 2026-12-30T23:51:16.277947+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-30T23:53:04.596448+00:00 (updated-by): Updated: section:notes
- 2026-12-30T23:58:29.041435+00:00 (updated-by): Updated: section:steps
- 2026-12-31T00:08:21.149915+00:00 (updated-by): Updated: section:steps
- 2026-12-31T00:09:09.206064+00:00 (updated-by): Updated: section:notes
- 2026-12-31T01:54:36.119271+00:00 (state-transition): State: pending → in_progress
- 2026-12-31T01:54:36.410215+00:00 (updated-by): Updated: section:steps
- 2026-12-31T02:50:01.106369+00:00 (updated-by): Updated: section:notes
- 2026-12-31T03:21:41.948366+00:00 (updated-by): Updated: section:notes
- 2026-12-31T03:57:38.472300+00:00 (updated-by): Updated: section:notes
- 2026-12-31T04:26:01.908952+00:00 (updated-by): Updated: section:notes
- 2026-12-31T04:33:15.098492+00:00 (updated-by): Updated: section:notes
- 2026-12-31T05:08:10.313484+00:00 (updated-by): Updated: section:steps
- 2026-12-31T05:58:29.822057+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-31T06:03:31.731226+00:00 (updated-by): Updated: section:steps
- 2026-12-31T06:34:29.105542+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-31T06:41:34.239571+00:00 (updated-by): Updated: section:steps
- 2026-12-31T08:23:00.915711+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-31T10:45:59.966781+00:00 (updated-by): Updated: section:notes
- 2026-12-31T11:57:02.031385+00:00 (updated-by): Updated: section:notes
- RV9915
- 2026-12-31T12:14:36.999078+00:00 (updated-by): Updated: section:notes
- 2026-12-31T12:15:01.188068+00:00 (updated-by): Updated: section:notes
- 2026-12-31T12:15:17.829285+00:00 (updated-by): Updated: section:notes
- 2026-12-31T12:36:15.016917+00:00 (updated-by): Updated: section:notes
- 2026-12-31T15:07:24.357366+00:00 (updated-by): Updated: section:notes
- 2026-12-31T16:08:39.904759+00:00 (updated-by): Updated: section:notes
- 2027-01-01T02:47:36.120898+00:00 (updated-by): Updated: section:notes
