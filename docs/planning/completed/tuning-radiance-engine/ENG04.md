---
id: ENG04
order: 0
plan: tuning-radiance-engine
state: completed
created-at: '2026-11-10T13:12:01.542345+00:00'
breadth: ''
skill: intermediate
created-by: agent
priority: P3
work: L
---

# Supported KV format, retained-session and context-capacity decisions

## Description

**Finished, 28 December 2026.** The cache formats are decided; see the end of the notes.

Compare supported native BF16, FP8, i8 where available, and BigCherry bf16_i8; retain bf16_fp8 only where measured useful. Existing RSC03/RHP10 and ENG09 evidence supplies baseline capacity and performance. Retired fp8_v4/k6_v4 are not positive qualification targets. Keep 8-bit minimum unless explicitly approved. Do not claim a 1M single session from aggregate context.

## Steps

1. Reuse exact current baseline; compare supported formats at real model/context and concurrency limits, with BF16 reference and K-only/V-only attribution when useful. 2. Measure retained-session and admission boundaries, per-format speed, quality and actual capacity; preserve current 8-session Flash-Next FP8 capacity. 3. Qualify native i8 on approved target before offering; lower precision only if explicitly approved. 4. Report unsupported cells and refusal; no separate legacy packed format sweep or unsupported 1M session.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

A table per format and context depth with the policy state, plan key and build recorded; quality for the lossy formats against the BF16 reference.

## Effort & Risk



## Standards



## Acceptance Criteria

Record capacity, throughput, latency and BF16-reference quality for relevant supported formats on the current pin; explicit decision and refusal for unsupported formats, no silent capacity or quality loss. Preserve current configuration capability. RSC21/ENG10 retain separate host/streaming gates.

## Notes

Source: gateway prior-work audit 2026-11-10 (missing item 5). Old llama.cpp memory ceilings (QFN03/04) must not be copied into Radiance limits.

RV4754: qualify existing approved FP8/BF16/BF16-I8 formats and capacity boundaries in affected cohorts; new formats and comprehensive 1M/context matrix after baseline. Shared mode remains RSC16-18.

2026-11-29: judge this against the 2.3 baseline (ENG09): docs/evidence/2026-11-29-eng09-2.3-baseline and docs/evidence/2026-11-29-tp3-27b-baseline-2030.8. Earlier numbers and premises predate it.

Dense streaming is separate conditional research in ENG10, consuming ENG04 resident-format decisions and ENG09 baseline. Do not expand this format matrix to streaming or add a bump gate.

2026-11-30 owner-approved controlling cache scope: native 2.4.0 core/config.cpp:822-832 refuses fp8_v4/k6_v4 and accepts bf16/i8/i6r/i4r/fp8. Drop mandatory legacy packed-cache sweeps; refuse obsolete formats once MEN24 verifies no supported consumer. RAD38 K16/V8 implementation superseded by completed VTP43/ENG06; retain unique long-context Flash-Next BF16-reference quality, K-only/V-only precision attribution where useful to decide retained formats, context capacity/retained sessions and quality gates here. Compare supported bf16, bf16_i8 (preferred), fp8 (capacity), native i8 when approved target supports it; bf16_fp8 only if actual use or measured value. i6r/i4r below owner 8-bit floor are not required absent explicit approval. No silent capacity loss: current 8-session Flash-Next fp8 remains. RSC21/ENG10 retain independent host/streaming gates.

2026-11-30 RV4861: absorbs VTP45 steps4/7: helper-free R9700 supported KV variants via native YAML, short serve, exact model/format and ngram admission; previous io_uring/seccomp blocker explicit, never disable security automatically. Use existing named config and supported native ngram placement if available, record blocked cell otherwise. Quiet matched layout smoke R9700/7900/6900 where actual supported consumer, repeated arms and ngram residency; compare earlier evidence, retired packed formats refusal only. No unnecessary repeat of compatible ENG09/current baseline.

2026-12-15 parked: KV format and capacity decisions do not move single-stream speed; shipped formats stay.

**Finished, 28 December 2026: the cache formats are decided.** Layouts use 16-bit keys with 8-bit values, or 8-bit for both, chosen for each layout; 8 bits is the lowest the owner accepts. `fp8_v4` and `k6_v4` are refused. Nothing is left to measure for the decision. A model or card that gets a new format does so in its own item, with its own quality run.

## Change Log

- 2026-11-10T13:12:01.542345+00:00 (created-by): Created by agent
- 2026-11-27T15:13:58.181503+00:00 (updated-by): Updated: section:notes

## Notes Append

2026-11-28: narrowed to the cache-format quality and speed decisions (fp8, fp8_v4, k6_v4 against bf16/bf16_i8), retained-session behaviour and supported context limits; capacity and speed numbers come from ENG09's 2.3 baseline instead of a separate matrix. A 1M single session is not a qualified capability of the 262,144-context Qwen checkpoint. Shared capacity stays RSC16-18; XDP02 stays separate (it changes which device owns attention layers).
- 2026-11-28T12:55:37.692832+00:00 (updated-by): Updated: section:notes_append
- 2026-11-29T01:00:35.483154+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4757
- 2026-11-29T02:23:15.846112+00:00 (updated-by): Updated: section:notes
- RV4761
- 2026-11-30T00:02:25.568145+00:00 (updated-by): Updated: section:notes
- 2026-11-30T00:05:02.210320+00:00 (updated-by): Updated: section:notes
- 2026-11-30T00:24:58.467325+00:00 (updated-by): Updated: section:notes
- 2026-11-30T00:26:52.475010+00:00 (updated-by): Updated: section:notes
- 2026-11-30T00:30:11.784607+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:acceptance_criteria
- 2026-11-30T03:50:27.719772+00:00 (updated-by): Updated: section:notes
- 2026-12-15T12:52:49.342054+00:00 (updated-by): Updated: section:notes
- 2026-12-18T08:41:09.994720+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:17.566462+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:58:51.164709+00:00 (updated-by): Updated: section:notes
- 2026-12-28T05:59:18.019565+00:00 (state-transition): State: pending → completed
