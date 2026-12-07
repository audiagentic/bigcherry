# rad0098_explicit_rank_arch promotion evidence

Model: Qwen3.8-27B IQ8R (.rad), qwen27b-tp3-q8: TP3 over two RX 7900 XTX and an R9700 with an explicit ordered rank list; the fleet grouping is model-independent.
Mechanics: patch tests (apply on the pinned 2.6.0 tree after rad0016, replay as already-applied, atomic refusal of each missing, duplicated or drifted anchor, a harness running the patch's own grouping code on the cards:, rank-devices and neither shapes, a bump guard enumerating every one-architecture site in the pinned core), a g++ syntax-only compile of the composed fleet.cpp, and patch-lint, all card-free.
Activation: without models.NAME.cards and without rank-devices the grouping is the stock 2.6.0 partition and the stock messages (unchanged behaviour). With either, the cards are one group in the listed order, as before 2.6.0; the explicit-list path is exercised by the Gate E qwen27b-tp3-q8 start on the release that carries it. NOT demonstrated on a card yet.
Identity: unchanged behaviour for any model that names neither cards: nor rank-devices, by construction (the overload returns the stock partition). No identity run exists.
A/B: none. Promoted at the owner's direction (2026-12-07, rad0083 precedent) with the release gate (Gate E qwen27b-tp3-q8 must start; flashnext layout must stay 193 s) in place of an on-card A/B; the owner accepts the risk.
