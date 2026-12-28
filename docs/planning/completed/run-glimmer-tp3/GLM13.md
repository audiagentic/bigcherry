---
id: GLM13
order: 0
plan: run-glimmer-tp3
state: superseded
created-at: '2026-12-22T19:09:55.761780+00:00'
breadth: ''
skill: advanced
created-by: codex
work: M
priority: P1
---

# Bound next-step Glimmer drafting on the R9700 during XTX verification

## Description

**Merged into [ENG22](../../active/tuning-radiance-engine/ENG22.md) on 28 December 2026.** What is left, what is known and when to resume are there. This page keeps the full design and history.

Evaluate overlap for Glimmer TP2 with the R9700 idle. Four clients are primary. Retain ordinary synchronous DFlash2 by default. This item authorizes only an offline bound. Further work requires review. FMTP01–04 showed that promoted guesses can lose acceptance even when a guessed length matches.

## Steps

1. Replay fixed-seven acceptance counters separately by temperature. Compare all seven, the modal length and a batch of lengths. Count an exact hit only when the committed tokens including the correction or bonus match the guessed prefix.
2. If the bound survives, obtain ordered draft, correction and committed token traces, verification boundaries, generation IDs and feature availability before claiming exact replay. Keep timing and any implementation gated on separate review.

## Detailed Solution & Technical Design

The XTX pair owns target verification and commitment. The R9700 would propose the following step using isolated scratch. DFlash2 consumes five intermediate target states for each committed token. The new states do not exist when overlap starts. Token guesses cannot manufacture those states. With the current input contract there are zero complete fresh feature sets at launch. Delaying until features arrive or defining a different proposal with known probabilities needs separate evaluation. Never install guessed KV or sample from an unverified branch. Preserve RNG isolation and discard stale candidates on cancellation, slot reuse or a width change.

## Code Samples & Guidance

```text
verify = XTX.verify_async(n)
branches = predict_from_history_only(committed, drafts_n, budget)
ready = branches_with_supported_features_and_known_proposal_law(branches)
pending = R9700.propose_async(ready, private_scratch) if ready else empty
actual = commit_target(verify.wait())
match = pending.finished_exact_match(actual.tokens, generation, width)
if match and verifier_supports(match.proposal_law):
    verify_next_using_proposal_only(match)
else:
    redraft_from_verified_state(actual)
release_scratch_after_completion(pending)
```

## Files

This plan and the fixed-seven TP2 archive described in Validation. Read-only engine references are arch/common/rad_block_dflash2.h and core/sched. No runtime change.

## Validation

Card-free replay of the two post3435 Glimmer TP2 fixed-seven sweeps. Subtract metrics.load from metrics.0, then metrics.0 from metrics.1. For length k below seven count position k reached minus accepted, and for seven count final-position accepts. Checked reach[k+1] = accepted[k]. These pooled deltas include widths 1, 4, 5 and 8. They contain 1 and 3 more verifies respectively than summed round windows, so do not attribute pooled counts to individual loads.

| Temperature | Counts at lengths 0 through 7 | All seven | Top two | Top three |
|---|---|---:|---:|---:|
| 0 | 8, 3, 23, 97, 101, 174, 233, 708 | 52.56% | 69.86% | 82.78% |
| 1 | 17, 16, 40, 95, 117, 149, 248, 689 | 50.26% | 68.34% | 79.21% |

Choose 7, then 6, then 5 on the first sweep. The second sweep preserves that ranking. These are ceilings for those length guesses only. Neither ordered draft IDs nor correction or bonus IDs are present, so exact prefix hit rate and the effect on acceptance are unknown. For each fixed-width round upper-bound full accepts by floor(accepted drafts / 7), then sum and divide by total drafts / 7. Bounds from t0.json and t1.json are 61/73 and 61/73 at one, 254/298 and 250/298 at four, 504/596 and 500/623 at eight.

Smallest disproof uses the TP2 rank-zero synchronous profile. Assume every step hides all draft time, no transfer cost, unchanged acceptance. Compute draft / (target + wait) for the relative gain. The 1/4/8 draft, target and wait times in ms are (4.177,29.028,4.095), (5.441,37.657,4.028), (10.707,78.644,4.126). Ideal gains within that profile are 12.61%, 13.05%, 12.94%. At four clients the fixed benchmark two-repeat max/min minus one is 0.38% greedy and 1.52% sampled. Profiling forces synchronization. This is an optimistic screen, not a wall-time forecast. Do not multiply sequence hit fractions by batch time saved. One miss may still require a full batch redraft.

## Effort & Risk



## Standards



## Acceptance Criteria

Stop if even perfect overlap cannot beat four-client repeat spread. The ideal time bound clears that screen, but the existing feature contract cannot launch a faithful next block early. Stop here pending ordered traces and a viable feature strategy. No prototype or GPU run. Reject any later proposal that changes the target law, loses acceptance enough to erase the gain, or regresses one or eight clients beyond repeat variation.

## Notes

2026-12-23 (AEDT) parked, lead's decision. The item stays open and nobody works on it.
Done: step 1, the offline bound. Perfect overlap could gain about 13% at four sessions, more than the repeat spread, so the idea is not disproved.
It waits for two things: (1) traces that keep the order of draft, correction and committed tokens, because today's counters cannot say how often a guessed next block would have been right; (2) a way to give the drafter the features it needs before verification ends, which the engine does not offer.
Reopen when ENG22 records such traces for Glimmer, or when upstream adds early feature hand-over. No scope was removed.

2026-12-25, stopped. The bound is recorded (about 13 % at four sessions with perfect overlap). The engine cannot give the drafter the features it needs before verification ends, so nothing can be built now. Open it again when upstream offers that.

## Change Log

- 2026-12-22T19:09:55.761780+00:00 (created-by): Created by codex
- 2026-12-22T23:46:59.505335+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:12.468685+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:34.160908+00:00 (state-transition): State: pending → deprecated
- 2026-12-28T03:23:38.902236+00:00 (state-transition): State: deprecated → pending
- 2026-12-28T05:59:20.330819+00:00 (state-transition): State: pending → superseded
