# rad0153_rsc69_draft_vocab_spans promotion evidence

Model: qwen4-tp2-xtx-iq8r
Mechanics: the composed host test checks every rank at three and six ranks, the even split and the unaligned boundaries; the native reference test passes all 18 checks, equal scores and global order across a short final shard included.
Activation: on three cards every rank selects the device logit_rerank_i8 for its own span and declares the gather and merge; the served first guess was accepted 76.7 % against 62.5 % before the repair and 75.6 % on two cards.
Identity: the declared graphs of the five production layouts compare byte for byte with and without the patch; an even split is unchanged.
A/B: the three-card layout on the repaired build against the two-card production layout, stock power, pairs A B B A: 3 to 14 % more tokens/s, the cold 28,520-token prompt 12 % slower, 33 % more cache with every expert on a card; quality passed against a step-halved control. See docs/evidence/2026-12-30-qwen4-three-cards/README.md.
