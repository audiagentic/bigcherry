---
id: RUM66
order: 0
plan: patching-radiance-upstream
state: superseded
created-at: '2026-12-21T21:43:01.510738+00:00'
breadth: ''
skill: advanced
created-by: codex
work: L
priority: P1
---

# Three remaining 2.12 checks: Flash-Next gap at six sessions, Flash-Next 16/8 against 8/8 KV, and the 27B at maximum context

## Description

Three checks on Radiance 2.12 are still missing.

- Flash-Next at six sessions against 2.11: one pair with a saved placement calibration gave a p95 gap between output events of 112.43 ms on 2.12 against 75.20 ms on 2.11, without a repeat; without calibration it was 67.06 against 66.38 ms.
- Flash-Next with the 16/8 KV format against 8/8, which it still ships.
- The three-card 27B at its longest context, which has no paired result at all.

Everything else 2.12 changed is covered by the release gate on the releases since, or has its own item. Figures: docs/evidence/RUM64/README.md.

## Steps

1. Flash-Next, flashnext-4gpu, shipped settings (live moves off, no calibration loaded): six sessions, same prompts and seeds, order old, new, new, old, one lease per start. Record p50, p95 and longest gap, ms per step, tokens per step and total tok/s.
2. The calibrated pair, once more in the same order, only if live moves are to be switched on again. The setting is off by default (RUM57), so its result goes to RUM57 and does not hold this item.
3. Flash-Next KV format, bf16_i8 (16-bit keys, 8-bit values) against i8, on 2.12 only. Owner codex-rum64-212, after the kernel library work. The owner made 16/8 the default format and is waiting for the Flash-Next figures; flashnext-4gpu still ships i8.
   a. Same config in both arms, flashnext-4gpu, with only kv-cache-dtype changed. Do not compare it with flashnext-4gpu-bf16i8 as it stands: that config also halves the sessions to 4, so the comparison would mix two changes. Order A B B A, one lease per start.
   b. Record KV tokens and the longest session each arm admits at 8 session slots, expert memory on each card, ms per step, tokens per step and tok/s at 1, 4 and 8 sessions, prefill at 2K and 32K, and the kernel rows used for attention. If 16/8 is refused at 8 slots, record the refusal and repeat both arms at 4.
   c. Quality: record the expert route of a bf16 run once and replay it in both arms (method in docs/evidence/2026-11-16-vtp44-generic-kv-layouts). Plain KLD cannot rank KV formats on this model, because any change in arithmetic changes some expert choices. The November replay compared 16/8 with fp8, not with i8, so it does not answer this.
4. 27B, qwen27b-tp3-long-q8 (819,200 tokens): one cold prompt near the maximum on each release, with the needle check, time to first token, a 256-token reply and a warm repeat of the same prompt; then ten minutes with that session and three short ones.
5. The old arm of steps 1 and 4 is the last 2.11 release (2110.13.0) installed from its release files into a private folder. If it cannot start any more, use the recorded 2.11 figures and say so. Do not rebuild it.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/configs/, tools/lab/radiance/, docs/reference/engines/radiance/baselines/, docs/evidence/

## Validation

Smallest disproving test: step 1 alone. If the two new runs lie within the range of the two old ones, the shipped gap is no worse and no profiling follows. If they do not, profile one six-session step on each release before changing anything. Report every failed or refused start.

## Effort & Risk



## Standards



## Acceptance Criteria

Flash-Next p95 gap at six sessions on shipped settings is within the repeat range of 2.11, or the loss is recorded with its cause and an owner. Flash-Next with 16/8 and 8/8 KV has capacity, speed at 1, 4 and 8 sessions and replayed-route quality recorded side by side, and the owner has the figures to choose the default. The 27B at maximum context finishes on 2.12 with the needle found, no GPU fault and time to first token recorded beside 2.11.

## Notes

Phase 4 evidence audit after #3438. RUM67 covers release and installed Gate E. See docs/evidence/RUM64/README.md for the port and docs/evidence/RUM66/README.md for Glimmer. The following cells still lack complete matched evidence in this record. A missing record does not imply a failed run.

- Full deployed YAML inventory with fresh and reused plan admission, named restart, negative cases and per-rank memory and KV deltas for every topology. Qwen4 and 27B needed a first remeasurement.
- Complete accept results per retirement. Helper A/B used retired flags and helper KLD lacked an independent reference. Keep these unqualified. Attach the exact own-row and Hadamard checks to each relevant retirement.
- 27B long and capacity variants with three paired six-stream runs, 44K prefill, 27K cold first token, warm hits and ten minutes at maximum context. The quiet 1K/8K/34K single-user comparison does not substitute for these.
- Flash-Next three starts per release in both orders, tail/combine and cache variants, forced moves and stop behavior. The calibrated six-stream p95 gap still needs matched repeats. No live moves occurred in the calibrated runs.
- Qwen4 and Glimmer full variant coverage including R9700, tools and verification behavior under matched 1/8 load with repeat spread. Separate admission groups using #3437.
- Keep experimental Nano TP1, NCK08 paired placements, sparse scoring, mixed-cache and NCK10 helper checks separate. Attach independent evidence before claiming those cells.

2026-12-23 (AEDT) narrowed, lead's decision. The list above of cells without paired evidence is no longer the scope. Removed, with the reason:
- The full matrix of deployed layouts, plan admission and negative cases against 2.11: 2.12 has shipped and each release since passes the release gate on its layouts, so a complete comparison with 2.11 decides nothing.
- Flash-Next start-order repeats, tail and combine variants, forced moves and stop behaviour: live moves are off by default and belong to RUM57.
- Qwen4 and Glimmer variant coverage: Glimmer under load was measured here and its setting shipped (docs/evidence/RUM66); drafting per model is ENG22.
- Evidence per retired behaviour: patch removals are checked in their own PRs; the 2.11 losses still open are listed in RUM60.
- 27B capacity variant, 44K prefill and six-session triples: replaced by the one maximum-context check.
- Experimental Nano cells: they were never part of the shipped comparison.

2026-12-25, superseded. Comparisons with 2.11 decide nothing any more: 2.13 ships, and the owner cares about the latest release only. Flash-Next 16/8 against 8/8 is RSC46. The 27B at full length passed its key check on 2.12.1 (docs/evidence/2026-12-23-max-context-card-checks). Not done and dropped: the six-session gap against 2.11, and ten minutes under load at full length.

## Change Log

- 2026-12-21T21:43:01.510738+00:00 (created-by): Created by codex
- 2026-12-22T04:17:19.413024+00:00 (state-transition): State: pending → in_progress
- 2026-12-22T14:16:09.133151+00:00 (updated-by): Updated: section:notes
- 2026-12-22T23:46:57.439828+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-22T23:46:58.984086+00:00 (updated-by): Updated: section:notes
- 2026-12-22T23:48:41.525218+00:00 (updated-by): Updated: section:title, section:steps, section:acceptance_criteria
- 2026-12-22T23:48:43.354093+00:00 (updated-by): Updated: section:description
- 2026-12-25T10:19:10.461724+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:33.617730+00:00 (state-transition): State: in_progress → superseded
