# Unequal draft vocabulary spans

## Summary

Let the drafter rescore candidates with the exact head when tensor-parallel ranks hold unequal, tile-aligned vocabulary spans.

## Outcome

Validated on the promotion evidence below.

## Detail

The packed two-bit draft head uses 16-row tiles. The sharding decision now checks that the entire vocabulary split consists of nonempty whole tiles and that each rank's local width and offset match the canonical vocabulary partition. Codes and scales use the same explicit span wherever the split has unequal widths. The candidate gather and merge carry global token IDs, including when the final rank owns fewer rows.

The DFlash1 F32-logit head gathers the fixed-size candidate pairs for unequal spans. Its full-logit gather still serves even spans.

The rule also serves Mistral MTP. An uneven world whose vocabulary fits whole tiles can keep its Q2 head in auto mode and rerank the merged candidates against the exact head. Other worlds use the existing eligibility checks. DFlash2 reports a coarse head without exact candidate rescoring on rank zero.

The initial experiment is `rsc69-draft-vocab`. RSC69 checks the declared spans, the exact rerank and merged shortlist, and graph equivalence on the current production layouts before a served comparison.

### Promotion record

Tier: profile-evidence

Model: qwen4-tp2-xtx-iq8r
Mechanics: the composed host test checks every rank at three and six ranks, the even split and the unaligned boundaries; the native reference test passes all 18 checks, equal scores and global order across a short final shard included.
Activation: on three cards every rank selects the device logit_rerank_i8 for its own span and declares the gather and merge; the served first guess was accepted 76.7 % against 62.5 % before the repair and 75.6 % on two cards.
Identity: the declared graphs of the five production layouts compare byte for byte with and without the patch; an even split is unchanged.
A/B: the three-card layout on the repaired build against the two-card production layout, stock power, pairs A B B A: 3 to 14 % more tokens/s, the cold 28,520-token prompt 12 % slower, 33 % more cache with every expert on a card; quality passed against a step-halved control. See docs/evidence/2026-12-30-qwen4-three-cards/README.md.
