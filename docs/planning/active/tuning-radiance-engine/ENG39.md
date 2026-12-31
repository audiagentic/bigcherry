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
2. [x] Review and qualify alternative drafters separately with identical inputs, schedule and residency. Test the two-token split on the other two ranks with 20/46/46 and the owner hot set. Compare writing, Python, maths and copying. Keep the stock weights as the default. Log any differing outputs and any experimental dependencies.
3. [x] Replace private launcher assumptions with one explicit, validated configuration. Bind the expert device, heat, memory, topology, kernel availability and failure behavior to startup and shutdown. Reject unsupported layouts before a large allocation. Never silently use a CPU fallback. Keep stock paths unchanged.
4. [ ] Reproduce owner, cold route, prequeue, pre-sum, cache, placement and kernel checks. Time individual and batched prefill and generation at 1/4/8 clients under equal settings. Check long context, session admission at pressure, host reserve, process and system swap, kill/stop, prefix restore and rollback.
5. [ ] Publish measured limits, installation, exact runtime dependencies and rollback. Run focused and affected native checks, required CI, the name scan and release qualification on the exact candidate. Commit the eligible changes. Keep unqualified hardware or model combinations explicitly excluded.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/, layouts/radiance/, tools/lab/hy41/, tools/lab/integrated/, docs/evidence/, docs/reference/engines/radiance/

## Validation

Verify source digests and native launch, compare numerical gates and per-request output, record per-role VRAM, RAM, KV and waits, and rerun complete service lifecycles under pressure. External helper control was 969 long input tokens/s. The locked engine reached 1,828 and 40.10/121.26/194.76 aggregate writing tokens/s. Compare fresh controls with trial spread.

## Effort & Risk



## Standards



## Acceptance Criteria

Production status requires a reproducible artifact, explicit validated roles, one real engine, supported kernel and model combinations, bounded memory at pressure, acceptable output fidelity, measured benefit, recovery, rollback and no regressions on existing layouts. Retain the working control wherever a challenger loses. Record remaining blockers with evidence before changing release defaults.

## Notes

31 December. [Seven matched draft trials](../../../evidence/2026-12-31-hy41-accept/README.md) compared stock and DBlaze V3 under the 20/46/46 placement. All 117 planes passed readback. V3 improved depth-two maths by 4.9% and changed other depth-two speeds by under 1%. All tested draft arms diverged on most long completions. The temporary 200.64 GiB model copy was retired after the runs. Keep the original stock weights. The separate 34/39/39 target proceeds without drafting.

31 December. Clean reproduction with the stock composed Radiance 2.14.0 source and the private additions at fe2169775. The initial prefix lacked the SDK record and refused startup. Binding the verified SDK enabled the clean control. It reproduced 1,822 long prompt tokens/s and 40.12, 120.51 and 193.12 writing tokens/s for one, four and eight clients. All 20 short answers passed, but only 35 of 40 four-token openings matched the earlier trial. Preserve the release and lab fallback while qualifying native admission. The fresh control required a second sizing pass to raise the host pool from 17,927 to 19,470 MiB per rank. Test the latter as a starting hint. Correct the inherited report of eight full million-token sessions, since the 1M ceiling is shared.

31 December. Native profile built from clean sources with a 19,470 MiB per-rank host pool hint. Verified all 129 runtime files and the source inventory. The dedicated front refused an altered layout and mismatched model before sizing. All 40 offline checks, native device discovery and admission checks, and 3,000 standalone changing-pressure batches passed. The earlier native pilot slowed down despite equivalent single-stream output. The HIP queue limit of twelve worsened this to 19.35, 41.52 and 66.55 aggregate writing tokens/s. Discard that setting. Check contention between prefill, immediate and queued expert streams before qualification.

31 December. A higher memory hint still triggered two passes and added 1,543 MiB per rank to the plan. Restored the 17,927 MiB seed, which measured at 19,470. Allocating decode streams before the first prompt and skipping unused immediate streams cut the average primary waits from 74/2/76 to 6.4/2.6/3.5 microseconds. Two fresh starts of the final private prefix measured 41.38/129.58/211.70 and 41.38/129.49/211.97 aggregate writing tokens/s. Long prefill was 1,810 on both. Short answers passed 20/20 on each. Concurrent free writing was not bit-identical. Check pressure, restore and operational recovery separately. The profile remains outside the released lane.

## Change Log

- 2026-12-31T12:14:24.347069+00:00 (created-by): Created by agent
- 2026-12-31T12:14:33.979140+00:00 (state-transition): State: pending → in_progress
- 2026-12-31T12:15:03.355233+00:00 (updated-by): Updated: section:description
- 2026-12-31T12:36:13.892940+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-31T12:56:33.806034+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-31T13:10:45.731801+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-31T13:26:43.870767+00:00 (updated-by): Updated: section:notes
