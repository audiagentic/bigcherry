---
id: ENG31
order: 38
plan: tuning-radiance-engine
state: in_progress
created-at: '2026-12-30T21:37:04.764399+00:00'
breadth: ''
skill: advanced
created-by: agent
work: M
priority: P2
---

# 2. Capture dedicated helper behavior and a replay reference

## Description

After ENG30. Establish the cost and semantics of the standalone helper path before changing process boundaries. Keep the hardware set and workload fixed where possible.

## Steps

1. [ ] Qualify the Qwen4 IQ8R R9700 plus two XTX helpers and the two-XTX TP2 plus R9700 helper at 32K. Compare resolved settings against ENG30, including heat, checkpoint, cache, session and lane settings. Check each heat file covers the right rank and model. Refuse an incomplete rank-zero-only map. IQ4R is a separately labelled fit control only.
2. [ ] Capture route IDs, activation rows, coefficients, packed weights, scales, ownership generation and expected per-layer results on synthetic inputs. Include skew, balanced and changing popularity, empty owners, uneven last tiles, duplicate rows, mixed prompt/decode and maximum top-k. Exercise all small-lane boundaries and large-lane fallback.
3. [ ] Measure prequeue off versus auto, lane selection, sparse versus full-row copies, host versus device combine where supported, route masking, rank fan-out, hot-first versus balanced placement and power-save transitions. Confirm active paths in traces. Baseline host startup reads, read-ahead, mapping, worker bootstrap, cancellation, crash recovery and drain.
4. [ ] Save a deterministic CPU or trusted device replay oracle and negative cases. Record transport bytes, queue depth, launch count and where time is lost before choosing the first optimization.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

layouts/radiance/test/qwen4-*.yaml, engines/radiance/components/moe-remote/{ADMISSION.md,NATIVE_PREQUEUE.md,expert_reader.h,worker_combine.h}, rad0043 and rad0044, tools/lab/radiance/{helper-capture.sh,helper_trace_split.py,expert_layout_ab.py}.

## Validation

Replay one captured layer and a complete sequence under the ENG29 rules. Confirm exactly one weighted contribution per selected route. Test an absent worker, stale generation, exhausted slots and a refused kernel. Record how the existing path surfaces failures.

## Effort & Risk



## Standards



## Acceptance Criteria

Recorded oracle and paired TP3/helper baselines exist, with active options proven. Test variants with different settings cannot be used to claim a single-feature speedup. Supply the corpus to ENG32.

## Notes

30 December. [Dedicated helper controls](../../../evidence/2026-12-30-integrated-qwen/README.md) passed cold and repeated retrieval. The complete TP1 route histogram counts (1,158 training positions plus 28 canary positions) × 8 routes per layer. The CPU replay is synthetic. Native tensor capture, lane and fault tests are still required.

30 December. [Dedicated helper controls](../../../evidence/2026-12-30-integrated-qwen/README.md) passed cold and repeated retrieval. The complete TP1 route histogram counts (1,158 training positions plus 28 canary positions) × 8 routes per layer. The CPU replay is synthetic. Native tensor capture, lane and fault tests are still required.

Standalone helper prequeue off yielded 69.82 writing and 69.95 code tokens/s with the 14 texts unchanged. Both XTXs recorded zero prepared lanes. The corresponding auto runs delivered 104.43 and 104.27. See docs/evidence/2026-12-30-integrated-hy41. Eighteen host protocol tests and both GPU component tests on all four devices passed. Native intermediate replay and additional transport variants remain open.

## Change Log

- 2026-12-30T21:37:04.764399+00:00 (created-by): Created by agent
- 2026-12-30T21:51:35.501234+00:00 (state-transition): State: pending → in_progress
- 2026-12-30T22:03:21.496995+00:00 (updated-by): Updated: section:notes
- 2026-12-30T23:20:31.462202+00:00 (updated-by): Updated: section:notes
