---
id: ENG39
order: 0
plan: tuning-radiance-engine
state: in_progress
created-at: '2026-12-31T12:14:24.347069+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P1
---

# Lock, reproduce and qualify four-device Hy4.1 integrated inference

## Description

Owner requests production readiness after [ENG37](ENG37.md) and [HY01](../run-hy41/HY01.md). Apply [RV9915](../../completed/tuning-radiance-engine/reviews/ENG37/RV9915.md). Lock the throughput target before further changes. The [reference](../../../evidence/2026-12-31-hy41-xtx/README.md) is fourram4 at fe2169775. This is a baseline, not a release qualification.

## Steps

1. [x] Freeze exact inputs and reproduce a clean build. Lock Radiance 2.14.0, the model conversion and hot-first order, stock power, one 1,048,576-position INT8 pool on rank zero, RAM Engram, eight slots, 1,024-row prompts, exact tuned exchange, 168/172/172 whole-expert owners, 34/39/39 cold experts per layer on the expert-only device, the owner's top 80 pinned and 4 GiB host overlap. No drafting on this control.
2. [x] After correcting W4 packing, repeat the draft-off control, stock and DBlaze comparisons. Review and qualify alternative drafters separately with identical inputs, schedule and residency. Test the two-token split on the other two ranks with 20/46/46 and the owner hot set. Compare writing, Python, maths and copying. Keep the stock weights as the default. Log any differing outputs and any experimental dependencies.
3. [x] Replace private launcher assumptions with one explicit, validated configuration. Bind the expert device, heat, memory, topology, kernel availability and failure behavior to startup and shutdown. Reject unsupported layouts before a large allocation. Never silently use a CPU fallback. Keep stock paths unchanged.
4. [x] Retire obsolete build paths and experiment switches, move remaining topology and budget decisions to runtime, and review surviving kernels and patches. Check supported geometry at admission without binding local names or digests to binaries. Keep the fault record and reference earlier revisions for retired paths.
5. [ ] Compare the single-owner control, owner broadcast and distributed attention layouts below. Measure communication and expert displacement together. Qualify each arm before timing. Keep drafting off until the trunk passes, then retest the XTX draft pair. Record a decision and evidence for each layout or a measured reason to stop that branch.
6. [ ] Requalify the corrected build with fixed expert residency. Reproduce owner, cold route, prequeue, pre-sum, cache, placement and kernel checks. Time individual and batched prefill and generation at 1/4/8 clients under equal settings. Check long context, session admission at pressure, host reserve, process and system swap, kill/stop, prefix restore and rollback.
7. [ ] Publish measured limits, installation, exact runtime dependencies and rollback. Run focused and affected native checks, required CI, the name scan and release qualification on the exact candidate. Commit the eligible changes. Keep unqualified hardware or model combinations explicitly excluded.

## Detailed Solution & Technical Design

### Step 5. Distribute attention without three copies of the million-token history

The [reviewed private build](../../../../tools/lab/hy41/README.md) still needs its first hardware canary. The [architecture patch](../../../../tools/lab/hy41/architecture.patch) overrides the nominal head split on TP3. Every trunk layer currently uses rank zero for attention. Standard MLA head partitioning leaves each attention rank reading the same latent rows. The selectable alternatives below require engine changes. Do not publish YAML that the engine would silently map back to rank zero.

The [previous instrumented run](../../../evidence/2027-01-02-hy41-drafting/README.md) covered 199 steps. Gate and output projections took about 6.62 ms per step on the owner, versus 1.52 ms for the two MLA sink operators combined. All-reduce time averaged 7.16 ms on the owner and about 22 ms on either projection rank, including waits. These overlap. The profiler adds barriers, and this short writing sample does not predict full-cache performance. Start with projections and sliding attention to exploit idle compute. Use layer ownership to test capacity and balance. A layer still waits for the preceding layer.

#### Fixed control and runtime contract

One engine. In the trial the R9700 is A, the XTX pair B and C, and the 6900 XT runs whole experts outside TP. Resolve roles from the native layout and inventory. Retain one shared 1,048,576-position INT8 pool, RAM Engram, 4 GiB host KV overlap, eight slots, 1,024-row batches, exact transport, prequeue, pre-summing, fixed heat and the same power policy throughout a comparison. Keep grouped prompt and norm14 excluded. Start with the reviewed draft-off control. Also reproduce the earlier 20/46/46 cold-bank placement with drafting off before comparing drafters. Keep the two control series separate.

Use one base layout plus small runtime overrides for layer owners, window head shares, projection shares and expert widths. Emit resolved owners, group offsets, kernels, byte budgets and actual device counters. No machine IDs, profile names or trial splits compiled in. Reject unsupported ownership, missing kernels, duplicate or uncovered pages, partial head groups and insufficient memory before service. Keep dense TP and the expert-only role independent of the current attention owner.

#### Trial matrix

The last two columns are planning estimates. Extra MiB per XTX covers selected weight and KV payloads only. Widths are candidate whole-expert partitions A/B/C if keeping the current 168/172/172 would fail admission. For every new partition run a matched single-owner control at that same partition. Compare the best complete layouts against the original control as well.

| Arm | Attention and KV | Extra MiB per XTX | Trial widths |
|---|---|---:|---|
| Control | A owns all 42 layers, exact reduction | 0 | 168/172/172 |
| Broadcast | Same placement, owner sends each finished attention output | 0 | 168/172/172 |
| P8 | A owns every KV row. Split sliding gate and output 48/8/8 heads | 360 | 176/168/168 |
| P16 | Same, 32/16/16 heads | 720 | 184/164/164 |
| S8 | Split full sliding attention 48/8/8, local 512-token windows | 942 | 184/164/164 |
| S16 | Same, 32/16/16 heads | 1,467 | 192/160/160 |
| L1 | Full-history layers 10/1/1, sliding on A | 804 | 184/164/164 |
| L2 | Full-history layers 8/2/2, sliding on A | 1,609 | 192/160/160 |
| L3 | Full-history layers 6/3/3, sliding on A | 2,413 | 208/152/152 |

1. Replace only the 42 one-contributor attention reductions with an owner broadcast where applicable. Preserve distributed FFN, expert and draft collectives. Verify ordering, visibility and graph replay. Use the faster correct exchange for later one-owner layers.
2. P8 then P16. Compute local gate columns from the replicated input while A attends. Scatter only the corresponding expanded, ungated value columns, apply local gates, project and reduce the partial outputs. Compare the extra scatter and any lost fusion against time saved. For BF16 values of width 256, the outbound payload per remote rank is 4 or 8 KiB per token per sliding layer. Preserve the reference on dense prompt and compact query paths.
3. S8 then S16. Compute the assigned sliding heads locally, including low-rank expansion. Replicate just the bounded sliding rows. This avoids P's scatter and retains one copy of the 12 long histories and their index. Test wrap, sink and shared-prefix semantics. Compare P16 and S8 with identical expert widths. Do not assume the larger split wins.
4. L1 through L3. Move the first one, two or three entries of [1, 9, 17] to B and [5, 13, 21] to C, using zero-based layer IDs. Keep layer 0 and the five DFly KV and index taps [25, 29, 33, 37, 41] on A. Verify taps from each model header. Move each layer's projections, full latent, index, raw tail and checkpoint ownership together. Replace the global attention flag with per-layer declarations and dispatch. Keep one writer for each group and stable logical layer IDs across save, restore and rollback. Measure effects on the serial path and owner heat.
5. Only if long-context profiling shows history reads or selection limiting throughput, prototype context parallelism. Stripe complete pages in a 2/1/1 cycle on untapped full layers first. Keep the pooled index on A for a first test, distribute globally selected page IDs and query rows, apply causal bounds, and combine partial maxima, exponential sums and weighted values with a stable global softmax. Count sinks once. Cover empty shards and ties. Price additional query, result and weight traffic before moving index selection. Compare to L3 and the best single-owner arm.

#### Budget check from the converted model directory

At 1M, each long layer costs 720 MiB before padding from 656 latent bytes and 64 pooled index bytes per position. Layers 1, 5, 9, 13, 17 and 21 each have about 84.37 MiB of attention and index entries. L3 therefore moves 2,160 MiB of history plus about 253 MiB of weights per XTX. The 30 sliding layers at eight clients require about 135 MiB per local window set before padding (30 × 512 × 1,152 × 8 bytes). P charges the remote share of 2,880.35 MiB of sliding gate and output weights. S charges 281.69 MiB of common attention entries, the remote share of 4,200.42 MiB of head weights and the windows. Verify actual relayout, scratch, retained weights and free headroom on every card.

One signed expert per routed layer costs 41 × 3,649,536 bytes, or 142.70 MiB. For the table, round each XTX cost up to whole groups of four experts per layer and move those ownership slots back to A. This estimates XTX relief only. A may spill more to RAM. Check all 512 experts and the pinned complements per layer, both owner and cold-bank capacity, host reserve, swap, transfer volume and routing heat. If shifting ownership is expensive, compare reassigning part of the existing cold bank from A to B/C without exceeding the measured fourth-device limit. Retune placement separately after isolating attention. Do not silently shrink KV or drop experts.

## Code Samples & Guidance



## Files

engines/radiance/, layouts/radiance/, tools/lab/hy41/, tools/lab/integrated/, docs/evidence/, docs/reference/engines/radiance/

## Validation

Verify source digests and native launch, compare numerical gates and per-request output, record per-role VRAM, RAM, KV and waits, and rerun complete service lifecycles under pressure. External helper control was 969 long input tokens/s. The locked engine reached 1,828 and 40.10/121.26/194.76 aggregate writing tokens/s. Compare fresh controls with trial spread.

For step 5, test the plan builder offline with permuted inventories, both model directories, unsupported splits and memory limits. Prove 42 layer assignments, all 12 long layers, five draft taps, the selected sliding heads, 512 routed experts per MoE layer and unique page ownership where required. Check host overlap and checkpoint round trips with a changed physical device order. Test state isolation across clients, window wrap, empty shards, cancellation and draft rejection. Compare each new kernel against its reference before integration.

Hardware runs require the owner's request. Use the GPU lease and exclusive build lease for timing. Start with the reviewed control and standalone decode comparisons, then the eight serial and one four-client exact-recall group from the [drafting trial](../../../evidence/2027-01-02-hy41-drafting/README.md). Stop on fault or mismatch and preserve records. Compare per-layer output, logits, selected IDs, greedy traces and tool responses to the corresponding control. Explain any numerical differences before timing.

At 1, 4 and 8 clients, rotate paired runs in both orders across at least three fresh starts. Use identical uncached prompts, deterministic seeds and output budgets. Sweep shared occupancy from short inputs to 128K, 512K and near 1M total, dividing the live pool across clients and reserving generation space. Test mixed arrivals and prefix restores separately. Time with profiling off. Profile matched requests separately on all devices. Report aggregate and per-client writing speed, uncached prefill, first-token and p95 inter-token latency, step time, accepted tokens, exposed waits, bytes exchanged, resident hits, promotions, pinned RAM and peak VRAM. Record member counts and routes per owner. Only combine winning changes after independent comparisons. Repeat with the stock depth-two draft pair gated to one active sequence. Keep DBlaze separate until long-output differences are resolved.

## Effort & Risk



## Standards



## Acceptance Criteria

Production status requires a reproducible artifact, explicit validated roles, one real engine, supported kernel and model combinations, bounded memory at pressure, acceptable output fidelity, measured benefit, recovery, rollback and no regressions on existing layouts. Retain the working control wherever a challenger loses. Record remaining blockers with evidence before changing release defaults.

Retain the previous layout unless a paired gain exceeds fresh-start spread, with no correctness, memory, restore or stability regression. Require decode at 1/4/8 clients and uncached prefill to stay within control spread or improve. Keep Pareto tradeoffs experimental. Judge the targets of 100 single-client writing tokens/s and over 2,000 uncached input tokens/s separately from copying. Record rejected arms, their limiting factors and a selectable rollback.

## Notes

31 December. [Seven matched draft trials](../../../evidence/2026-12-31-hy41-accept/README.md) compared stock and DBlaze V3 under the 20/46/46 placement. All 117 planes passed readback. V3 improved depth-two maths by 4.9% and changed other depth-two speeds by under 1%. All tested draft arms diverged on most long completions. The temporary 200.64 GiB model copy was retired after the runs. Keep the original stock weights. The separate 34/39/39 target proceeds without drafting.

31 December. Clean reproduction with the stock composed Radiance 2.14.0 source and the private additions at fe2169775. The initial prefix lacked the SDK record and refused startup. Binding the verified SDK enabled the clean control. It reproduced 1,822 long prompt tokens/s and 40.12, 120.51 and 193.12 writing tokens/s for one, four and eight clients. All 20 short answers passed, but only 35 of 40 four-token openings matched the earlier trial. Preserve the release and lab fallback while qualifying native admission. The fresh control required a second sizing pass to raise the host pool from 17,927 to 19,470 MiB per rank. Test the latter as a starting hint. Correct the inherited report of eight full million-token sessions, since the 1M ceiling is shared.

31 December. Native profile built from clean sources with a 19,470 MiB per-rank host pool hint. Verified all 129 runtime files and the source inventory. The dedicated front refused an altered layout and mismatched model before sizing. All 40 offline checks, native device discovery and admission checks, and 3,000 standalone changing-pressure batches passed. The earlier native pilot slowed down despite equivalent single-stream output. The HIP queue limit of twelve worsened this to 19.35, 41.52 and 66.55 aggregate writing tokens/s. Discard that setting. Check contention between prefill, immediate and queued expert streams before qualification.

31 December. A higher memory hint still triggered two passes and added 1,543 MiB per rank to the plan. Restored the 17,927 MiB seed, which measured at 19,470. Allocating decode streams before the first prompt and skipping unused immediate streams cut the average primary waits from 74/2/76 to 6.4/2.6/3.5 microseconds. Two fresh starts of the final private prefix measured 41.38/129.58/211.70 and 41.38/129.49/211.97 aggregate writing tokens/s. Long prefill was 1,810 on both. Short answers passed 20/20 on each. Concurrent free writing was not bit-identical. Check pressure, restore and operational recovery separately. The profile remains outside the released lane.

The first two 1,048,570-token cold requests plus six output tokens returned LEMON-7193 correctly at 67% and filled the single pool. Input rates were 1,328.38 and 1,329.43 tokens/s. The first warm probe stopped because it looked only at device KV as overlap moved entries to RAM. The corrected test required a resumable prefix, measured 1,047,552 of 1,047,769 tokens reused and 128 further tokens at 16.71/s, then confirmed 4,080 tokens restored from RAM for an independent seed. No movement failures or reclaim waits. Loss of the private child marked the session failed. Reopening the same work root measured again, passed tool use and stopped cleanly. Four-client retrieval showed incorrect letter case, also seen serially. Keep the exact check and record the separate explicit-copy prompt. Do not promote on throughput alone.

31 December 2026. [Qualification and rollback results](../../../evidence/2026-12-31-hy41-locked/README.md). A second full fill recovered MANGO-5682 at 24%, reused 1,047,552 tokens and generated 128 at 16.69/s. The independent return restored 4,080 tokens. All eight unequal requests totaling one shared million completed, with 522,192 positions sampled together. Only one of eight passed exact copying. No host swap-outs or OOM kills were observed. The private load check completed with no errors and four of four repeat matches. Rollback to the prior external helpers passed tool use and copied all 16 keys across matched groups. The locked integrated configuration copied four of 16 exactly. At 8,192 tokens with room for 16 output tokens, it preferred lowercase mon after LE on three of four LEMON trials. Both MANGO and PINE trials passed on each phrasing. Keep the helper control and do not promote. Step 4 records tests executed, including failures. Step 5 remains open for fidelity, a supported build and exact release qualification.

31 December 2026. The earlier three-card engine and external helper control each copied 8/8 serial keys. Reverting the XTX library alone or using a 512-row prompt batch did not fix the four-card path. Matched four-card builds without special pinning differed only in the active width of the expert bank. With zero width LEMON passed 4/4. With 32 per owner it passed 0/4. The MON minus mon log probability margin after LE went from above 15 to negative in all four cases. The fault tracks active fourth-device routing in this control. Do not blame a GPU family or lower the exact check. Before release, compare the same routed rows with local computation starting at the first differing layer. Separate the prompt gather and inverse, INT8 conversion, activation and weighting, then isolate pre-summing on decode. Require accurate matched retrieval, including independent vocabulary examples, before repeating speed and release qualification. Keep the earlier complete prefix available for rollback.

31 December 2026, follow-up from the matched controls. The first shadow prompt compared real expert rows on the three TP owners with the same slots computed on the fourth device. The directions disagreed from layer one. A direct file read skipped Radiance's signed I4 fragment conversion. The old HIP test seeded already arranged codes. Test from canonical bytes instead, check gate/up and down plus scales against native packing, then repeat the shadow and matched key checks. Treat all earlier four-device runs using that reader, including the alternative draft comparison, as historical observations only. Do not deploy those binaries.

31 December 2026. [Expert parity](../../../evidence/2026-12-31-hy41-parity/README.md) records exact native packing on all 4,592 selected experts, including scales. Across 930 real prompt comparisons the three owners each improved from near-zero cosine to above 0.9995. This is sampled prompt evidence. A separate unpinned grouped run hit a rank-2 GPU memory fault after one of four equal requests. A fresh process then saw no HIP devices. Avoid that combination and keep the locked engine off production. After driver recovery, confirm all four devices, check every owner with fourth_check, test the fixed profile with the same 16 key prompts and 8 serial keys, repeat short and full timing, verify restore and restart and remeasure drafting with the corrected reader. Diagnose the grouped fault separately before enabling movable XTX experts.

1 January 2027. [Recovery check](../../../evidence/2027-01-01-hy41-recovery/README.md) at 6e4b155fb passed eight uncached serial copies. The first four-client group hit a second GPU page fault in xtx_prompt on logical device 2, this time with fixed residency. The engine exited with code 70. Quarantine every binary with this kernel. Stop draft, pressure and throughput runs. Keep the original service unchanged. Only resume with operator approval, a fresh verified fallback and the same exact-copy gate before taking timings.

1 January 2027. After #4185 compare the locked reference with a separate RDNA3 prefill trial. Keep the engine, weight addressing, shared memory staging, routing, layouts, signed conversion and scales identical. Adapt the existing native RDNA3 accumulator from subgroup-scaled W4 to signed W4. Require matching output for gate/up and down on both XTXs at full and partial occupancy before loading the candidate. Repeat the exact serial and concurrent gates before 1/4/8 throughput, then shared-cache pressure and lifecycle tests on the winning eligible configuration. Keep xtx_prompt disabled. Stop on any card fault.

1 January 2027. The locked fallback at 07575905c passed 8 serial and 16 concurrent exact copies, the tool probe and 20 of 20 quality checks. Compare the four 86-entry tables on both XTXs with their host bindings before and after every grouped launch, check backing and replay the old wave indexing against actual route offsets. Treat an offset terminal below capacity as a masked tail only if all rows are covered. Keep raw pointers out of public evidence. Require a device test that detects deliberate launch, table and route errors before considering a monitored implementation. The original grouped binary stays quarantined. The first native half accumulator case differed in 11 of 442368 BF16 values, so hold it out of the service and compare a native BF16 version as well.

1 January 2027. [Pointer traces and projection tests](../../../evidence/2027-01-01-hy41-native-prompt/README.md). Both fallback traces passed the eight uncached single requests and the four simultaneous 32,762-token prompts that faulted previously. The expanded monitor checked 31,652 projections and 10,888,288 weight pointer entries at issue and completion. No unverified spans, changed pointers or row-coverage errors. This does not rule out a transient fault in the retired kernel. Its guarded standalone arithmetic replay differed from the fallback on both XTXs. Keep it out of the service. Native BF16 with a separate tile add and the same K order as the compatibility shim matched all 291,520,512 BF16 words per XTX. Retain the stock memory path. Require the same match before testing a packed converter in the service.

1 January 2027. Qualification stopped at a third device 2 GPU memory fault, in the four simultaneous 32,762-token prompts. The normalized FP16 experiment (norm14) had matched all 291,520,512 BF16 outputs per XTX and returned 8/8 uncached serial keys at 1,847.61 tok/s. The queue names moe_gemm_q_kernel with the registered R4D launcher and modified W4 arithmetic in libr3d-bc.so. The other 128 runtime files matched the fallback. No xtx_prompt was present. All three packets match the second XTX gate/up projection on different tables (32, 14, 38). Root cause unresolved. The packed BF16 trial completed 24/24 keys, a tool request and 20/20 checks with aggregate prefill 1,694/1,711/1,720 and generation 41.45/130.19/209.50 at 1/4/8 clients. Retain it for offline work only. No further GPU runs, full-cache pressure, draft comparison or promotion pending diagnosis and owner clearance. See [fault evidence](../../../evidence/2027-01-01-hy41-native-prompt/README.md#third-fault-on-the-registered-path).

1 January 2027 — [Offline fault comparison](../../../evidence/2027-01-01-hy41-fault-window/README.md). Both fixed failures last reported 59,392 tokens after an initial 896 + 128 split. Five controls began with 1,024 on one request. At matching progress the two controls with pointer tracing still differed on 2,292 of 2,378 rank 2 live route counts. No sustained XTX expert movement was observed. Cause unresolved. Keep GPU work stopped pending host diagnostics and owner clearance. Preserve the fault time, client and access type from the host log if available. Before a controlled fallback comparison, capture the exact per-request slice order, per-operation offsets and route identities, and monitor backing through completion. Separate the initial split from the arithmetic choice. Then vary only the physical XTX assigned to rank 2 to separate device from role. Neither faulting path is approved for reuse.

1 January 2027. Owner direction supersedes the experimental configuration lock. Qualification records the exact settings used, without compiling layout IDs, configuration hashes, power names or heat order into the program. Keep the native layout and work-root power profiles editable. Read placement, free memory floor and bank counts from runtime data. Keep only real implementation limits such as the current three tensor ranks plus one expert device, expert tensor shapes, available kernels and memory checks. The physical ordinal map comes from the live inventory. The old shell launcher has a separate machine-specific device file and is outside this test.

Resume the ordinary 1, 4 and 8 client measurements and cold retrieval groups. No separate soak is required. The next comparison uses the packed BF16 path, with a 2,750 MHz ceiling on both engine gfx1100 cards, no voltage command and no power change on the other cards. Saved startup power receipts for all eight earlier arms showed zero voltage offset on both XTXs. On the three failed starts their clock limits were 2,915/2,970, 2,915/2,960 and 2,930/2,965 MHz. The latest failed device still returns busy on live readback. Check live driver health and VRAM availability before launching. Driver recovery on the same boot is sufficient. Verify idle devices and zero offsets, record actual applied and restored controls, and stop on the first fault or failed retrieval. Neither faulting path is part of this experiment.

Portability requirement, 1 January 2027. Do not turn the qualification machine into a deployment requirement. Resolve physical device order from inventory and the native layout. Supply the extra role and its free-memory and bank limits, hardware queue count, rank widths and cold counts as runtime data. One algorithm uses an attention owner plus a projection pair and one expert role. That describes its execution contract, not a specific PCI topology. Reject an incompatible layout or unavailable kernel before serving. Changes to layout, profile, heat priorities or placement must not trigger a rebuild. Verify the staged ELF members have no host build paths or absolute library searches. Test reordered inventory and nonuniform partitions, then check a relocated prefix. Actual hardware testing on another host remains separate from local simulation.

2 January 2027. The performance targets are at least 100 generated tokens/s on a single writing stream and over 2,000 uncached input tokens/s. Report maths, code and copying separately. Report decode time per step and tokens advanced together. Count the first token in prompt evaluation and check generated text against the matched no-draft control. Preserve the 1M INT8 pool, RAM Engram and host overlap. Compare stock and DBlaze at equal depth on the same runtime with the same 20/46/46 expert banks. Record any concurrent throughput cost, numerical drift and failed starts. Use the runtime 2,750 MHz ceiling on the two projection cards at zero voltage offset for this comparison. Stop at the first device fault. Keep the retired grouped prompt and normalized FP16 kernels excluded.

2 January 2027. [Drafter and exchange comparison](../../../evidence/2027-01-02-hy41-drafting/README.md). At matched depth two DBlaze accepted 42.27% of writing proposals against 36.82% for stock. At four blocks end-to-end writing rose from 40.99 without drafting to 53.34 with stock and 59.53 with DBlaze. At four and eight clients DBlaze reached 126.82 and 204.27 versus 127.96 and 205.21 without drafting. Two, four and eight blocks gave 57.65, 57.84 and 57.86 writing tokens/s after the first token. The 12 long DBlaze outputs matched across that sweep. Nine differed from draft-off. All arms missed the same Python slice and passed 19/20. Do not promote either drafter. Keep stock weights and the four-block setting. Only copying exceeded 100 tokens/s and prefill remains below 2,000. The 1M pool was allocated, with pressure at full occupancy still open. Investigate the serial attention projections and the 42 per-step reductions with only one contributor.

2 January 2027. Incorporated [RV9916](../../completed/tuning-radiance-engine/reviews/ENG39/RV9916.md) in the [private build](../../../../tools/lab/hy41/README.md). One native packed BF16 prompt path remains, with prequeued whole experts and pre-summed returns. The build takes source, SDK, bundle and output. Model and heat files, power policy, ranks and placement are runtime inputs. The front and reader check dimensions, planes and slot ownership. The previous grouped prompt path and alternate trial launchers are retired. The old trial descriptions are available at 84705880d.

The rebuilt runtime passed seven signed W4 packing comparisons, the host ordering and admission tests, and 38 lab tests with 17 subtests. Stock and DBlaze model directories passed admission with the same binaries. The native explain command passed in the original and relocated prefixes with GPU execution disabled. A private build skips the minimum release comparison. All 95 staged ELF files passed the local path and placement scan. The SDK location is external metadata. The conversion was checked without rewriting the model. Kernel review, live correctness and pressure tests remain open. The earlier timings apply only to the earlier build.

2 January 2027. [Review of the trimmed build](../../completed/tuning-radiance-engine/reviews/ENG39/RV9917.md). **Unqualified on hardware.** The third fault occurred with modified FP16 arithmetic in run-norm14. No faulting instruction was identified. The earlier measurements do not cover this launch path. Before timing, check the integrated decode kernel against its standalone scalar reference on each projection card. Require exact serial recall and one simultaneous four-client recall group. Stop at the first fault or mismatch.

Removed the retired watcher and unused benchmark patch. The measured staging allowance per rank is now editable in experts.json and bounded by the host budget. The scheduler and architecture share the routed layer count. Diagnostic examples use format names because the packaged ELF scan rejects literal PCI addresses. A fresh source composition exposed a stale fourth.h in the previous staging tree. Refreshed both copies and rebuilt the affected targets. Seven native packing comparisons, rank permutations, both model admissions, 36 lab tests and 12 subtests passed. The removed tests covered the retired watcher. The relocated trial passed offline explain and the scan of 95 ELF files. The standalone GPU checks were compiled only.

2 January 2027. Step 4 merged in [#4191](https://github.com/audiagentic/bigcherry/pull/4191) as bc327d7af. The build remains unqualified on hardware. The step 5 matrix prices alternative ownership from the stock RAM model directory and earlier operator records. No proposed split has run. The old YAML head counts alone cannot select these variants.

2 January 2027. [Attention control and launch stop](../../../evidence/2027-01-02-eng39-attention/README.md). Reviewed single-owner control, 34/39/39 banks, no drafting. All 12 retrievals and 20 quality cases passed. Median aggregate generation at 1/4/8 clients was 40.99/127.98/205.32 tokens/s and wall prompt throughput through first token was 1640/1684/1691. This sized the 1M pool without filling it. No release qualification. Step 5 stopped before model broadcast. The standalone HIP harness segfaulted in host kernel lookup on a mixed inventory. No GPU page fault was reported. Preserve the stop and logs. Resume only with owner permission, using the offline-linked engine AQL check first. Validate all senders, replay and retrieval before any broadcast rate, then return to the matrix. No winner selected. P8/P16 remain unimplemented. S and L are compile-only prototypes.

2 January 2027. The owner authorised the corrected GPU harness. The engine-linked exchange test passed 44 bit-exact cases on each of three ranks, including 8- and 16-head transfers. In the private build the long-history groups can stay on the first rank or move in pairs, independently of sliding-window head or output projection splits. S8 first refused capacity. Once the last local window had reached its cap the planner still counted the remote long table as locally limiting. The corrected inverse and host-backed carve passed, including equal block counts across owners. The engine now reports a 178 MiB pool per window-only peer. S8 and S16 passed serial and concurrent retrieval and 20 short checks each. Neither improved eight-client throughput over the original control. Continue the layout and cold-bank trials. This is a partial-load screen, with no production change.

2 January 2027. [Attention placement trials](../../../evidence/2027-01-02-eng39-splits/README.md). The corrected AQL exchange passed 44 cases per rank. Finished 21 draft-off starts at 1, 4 and 8 clients with 1M shared INT8 capacity and Engram in RAM. All 252 retrievals and 416/420 short checks passed. The P16 repeat reached 43.03 tokens/s at one client but gave up 17.9% of prefill against the original control. Moving six long layers saved 4,320 MiB on the first rank and slowed writing at all three loads. Extending the donor limit to split ownership recovered 29–30 GiB pinned host memory. No promotion. Stopped the draft control before readiness after separate ENG29 R9700 copy faults. Its reported pinned-map fix matches our allocation method. Await owner clearance before a fresh exchange canary, draft-on comparisons and full occupancy tests.

2 January 2027. Owner authorised a fresh canary. [Draft-on comparisons](../../../evidence/2027-01-02-eng39-splits/drafting/README.md) at 49fb9fd13 passed all 132 AQL checks and 108 retrievals across nine starts. No GPU fault, all power settings restored. Keep full-history ownership on the first rank. P16 with the two-rank stock drafter reached 54.12/124.90/194.20 aggregate writing tokens/s at 1/4/8 clients. Its clean matched control reached 49.99/125.41/202.08. P16 reduced single-writer mean decode step time from 33.96 to 31.77 ms but cost 17.5% of eight-client prefill. Neither smaller split preserved eight-client throughput. Retain the previous settings. Five controls missed the Python slice. Long concurrent continuations differed even across repeated starts of the same layout. Keep the trials experimental. Compare the first divergent logits under controlled batch ordering with drafting off and on before full occupancy, recovery or release qualification.

2 January 2027. [DBlaze V3 with split projections](../../../evidence/2027-01-02-eng39-splits/dblaze/README.md) at e3403d0fc. Three clean starts, all 36 retrievals passed, 58/60 short answers, no GPU fault. At 1/4/8 clients the original wrote 58.40/126.14/204.07 tokens/s and processed prompts at 1602/1684/1692. P16 wrote 51.95/124.58/194.65 with prefill 1307/1384/1397. Its matched placement control wrote 54.08/125.61/199.64. Keep the original as speed reference. Only P16 passed the Python slice. Outputs diverge across layouts and concurrent replays, so none qualifies. Next measure per-rank waits, single-owner transfers and draft step cost.

2 January 2027. [Per-rank profiles and exchange trials](../../../evidence/2027-01-02-eng39-splits/exchange/README.md) completed. P16 stripe transfers occupied 0.87/5.74/5.74 ms per profiled step with DBlaze. The XTX draft vocabulary projection took about 1.08 ms per card. Changing transfer geometry, then broadcasting only the target and draft attention owner's results, cut the original layout's counted reductions from 94.47 to 47.23 per step. Writing stayed at 58.13/125.80/204.14 tokens/s and prefill fell to 1570/1628/1630. P16 still trailed it. No promotion. No new GPU faults. All 84 retrievals passed across the seven timed arms including two prior controls. Three original-layout starts missed the same slice question. Keep next-layer prefetch off pending a measured multi-rank scheduling solution. Isolate XTX projection cost, dense prefill transfer volume and concurrent output divergence before changing the design.

2 January 2027. [XTX kernels and expert transfer overlap](../../../evidence/2027-01-02-eng39-splits/kernels/README.md). Nine isolated DBlaze V3 starts, all 108 retrievals passed, power restored, no GPU fault. The XTX Engram reference is libgeneric. Rejected a matrix tile that differed on 3,140 synthetic outputs. The ascending-K FMA tile and paired tiled vocabulary projection matched both serving references and all three single-writer texts. At 1/4/8, writing rose from 58.34/126.59/203.97 to 59.78/127.63/205.59 tokens/s. Two expert prompt streams cut sender waits 26–39% but gave 59.86/127.78/204.50 writing and 1613/1682/1690 prefill. Keep the original expert queue and the exact kernels as the next lab control. The slice answer still fails (19/20). Do not promote. Next measure long-prompt device costs and draft efficiency. At 31 ms even three tokens per step fall short of 100 tokens/s.

2 January 2027. [DBlaze depths and adaptive verification](../../../evidence/2027-01-02-eng39-splits/adaptive/README.md) on ordered Engram with the paired vocabulary head. Fixed depth two remains the general writing reference at 59.69/128.62/205.84 tokens/s at 1/4/8 clients. Only 3 of 192 writing steps reached position seven. At the same 12% row cost and matching reply digests and verification histograms, shortening the proposal improved 53.54 to 56.50 single-stream. A 10% four-row cap gave 54.70. Copy reached 161.95 after the first token at fixed seven. Neither general writing at 100 nor prefill at 2,000 was reached. Twelve measured starts passed 144/144 retrievals and 228/240 short checks, missing the same Python slice on each start. No GPU fault, settings restored. Lab only. Exact text agreement, full-pool pressure and production qualification remain open.

2 January 2027. [Attention projections and verification routing](../../../evidence/2027-01-02-eng39-splits/projections/README.md). The XTX half gates kept the 1M INT8 cache on the R9700 but lost 8.3% at eight clients against the identical local-gate runtime. The R9700 tile sweep did not beat the fixed-two reference either. The 9–256-row local prompt shortcut also caught speculative verification. Using the fourth card through 24 rows raised four/eight-client all-lane writing from 69.38/97.18 to 93.50/181.92 tok/s. Estimated nonresident demand on the two XTXs at eight fell from 696/712 to 15/16 MiB per engine step. Keep one active draft lane at 59.69/128.62/205.84. Next, test shorter verification under load against the measured 59.81 ms decode break-even time at eight clients, and check long continuations before any promotion. Each measured start passed 12 retrievals but missed the Python slice and concurrent writing changed. No GPU fault. Lab only.

## Change Log

- 2026-12-31T12:14:24.347069+00:00 (created-by): Created by agent
- 2026-12-31T12:14:33.979140+00:00 (state-transition): State: pending → in_progress
- 2026-12-31T12:15:03.355233+00:00 (updated-by): Updated: section:description
- 2026-12-31T12:36:13.892940+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-31T12:56:33.806034+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-31T13:10:45.731801+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-31T13:26:43.870767+00:00 (updated-by): Updated: section:notes
- 2026-12-31T14:12:34.772395+00:00 (updated-by): Updated: section:notes
- 2026-12-31T15:17:48.694138+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-31T15:42:12.772716+00:00 (updated-by): Updated: section:notes
- 2026-12-31T15:58:03.116380+00:00 (updated-by): Updated: section:notes
- 2026-12-31T16:08:33.358361+00:00 (updated-by): Updated: section:steps, section:notes
- 2027-01-01T02:47:35.958906+00:00 (updated-by): Updated: section:notes
- 2027-01-01T03:12:46.010398+00:00 (updated-by): Updated: section:notes
- 2027-01-01T03:28:32.492033+00:00 (updated-by): Updated: section:notes
- 2027-01-01T03:54:47.286976+00:00 (updated-by): Updated: section:notes
- 2027-01-01T04:25:23.758504+00:00 (updated-by): Updated: section:notes
- 2027-01-01T05:51:00.584583+00:00 (updated-by): Updated: section:notes
- 2027-01-01T06:39:06.452436+00:00 (updated-by): Updated: section:notes
- 2027-01-01T06:52:12.180868+00:00 (updated-by): Updated: section:notes
- 2027-01-01T06:56:27.179319+00:00 (updated-by): Updated: section:notes
- 2027-01-01T21:07:23.617244+00:00 (updated-by): Updated: section:notes
- 2027-01-01T21:54:28.475942+00:00 (updated-by): Updated: section:steps, section:notes

## Reviews

- RV9916
- 2027-01-01T22:23:07.268911+00:00 (updated-by): Updated: section:notes
- RV9917
- 2027-01-01T22:30:37.354630+00:00 (updated-by): Updated: section:notes
- 2027-01-01T23:14:17.813018+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:validation, section:acceptance_criteria, section:notes
- 2027-01-01T23:41:39.581485+00:00 (updated-by): Updated: section:notes
- 2027-01-02T00:39:11.922845+00:00 (updated-by): Updated: section:notes
- 2027-01-02T01:51:58.000663+00:00 (updated-by): Updated: section:notes
- 2027-01-02T05:08:01.254581+00:00 (updated-by): Updated: section:notes
- 2027-01-02T05:40:12.041581+00:00 (updated-by): Updated: section:notes
- 2027-01-02T06:23:46.195983+00:00 (updated-by): Updated: section:notes
- 2027-01-02T09:45:35.384466+00:00 (updated-by): Updated: section:notes
- 2027-01-02T11:06:13.749892+00:00 (updated-by): Updated: section:notes
- 2027-01-02T12:11:36.458774+00:00 (updated-by): Updated: section:notes
