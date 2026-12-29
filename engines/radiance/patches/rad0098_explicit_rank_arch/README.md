# rad0098_explicit_rank_arch

**Status:** untested
**Plan item:** RUM38

## Summary

A model whose config names its cards (`cards:`, in the listed order) or its ranks (`--rank-devices`) is exempt from Radiance 2.6.0's one-architecture TP rule; a model that names neither keeps it.

## Outcome

Experimental, host-tested; promoted to the production set for Gate E on the release (owner-directed, no on-card A/B).

## Detail

### Why

Release 2060.0.0 (Radiance 2.6.0) failed Gate E on `qwen27b-tp3-q8`: `models.qwen27b: tp 3 needs 3 cards of one architecture; at most 2 share an architecture among 0,1,2`. Upstream 2.6.0 groups candidate cards by architecture in `core/fleet/fleet.cpp` and refuses a tensor-parallel group that does not fit one group. Mixed worlds are a BigCherry layout, selected by an explicit ordered rank list (`--rank-devices`, rad0016; a managed start binds it from the admitted engine devices when the world holds more than one card type).

### What

`Fleet::group_by_arch(cards, entry)`: with `entry.cards` or `entry.cfg.rank_devices` non-empty, the cards are one group (the listed order); otherwise the stock partition. The four sites call it with the model's entry, and where cards of different architectures were chosen from a `cards:` list the fleet fills `rank_devices` from them so the engine takes the rad0016 path:

| site | stock behaviour | with cards: or a rank list |
|---|---|---|
| `choose_cards` | groups smaller than tp erased, first group used | all cards one group, as in 2.5.0 |
| restore after park | eligible cards counted per architecture | counted as one group |
| room plan | one plan per architecture | one plan for the listed cards |
| startup and reload validation (`check_model_cards`) | `tp needs N cards of one architecture` | tp against the card count |

Not changed: the engine's own device check (`Engine::start`, rad0016's admission of the explicit list), the messages, and any model that names neither `cards:` nor `rank_devices`.

### Verification (card-free)

`engines/radiance/patches/rad0098_explicit_rank_arch/tests/test_rad0098_explicit_rank_arch.py`: composed on the pinned tree after rad0016, applies, replays as already-applied, refuses each missing, duplicated or drifted anchor atomically; the composed `fleet.cpp` passes a syntax-only compile. Gate E on cards is the qualification.

### Promotion record

Tier: profile-evidence

Model: Qwen3.8-27B IQ8R (.rad), qwen27b-tp3-q8: TP3 over two RX 7900 XTX and an R9700 with an explicit ordered rank list; the fleet grouping is model-independent.
Mechanics: patch tests (apply on the pinned 2.6.0 tree after rad0016, replay as already-applied, atomic refusal of each missing, duplicated or drifted anchor, a harness running the patch's own grouping code on the cards:, rank-devices and neither shapes, a bump guard enumerating every one-architecture site in the pinned core), a g++ syntax-only compile of the composed fleet.cpp, and patch-lint, all card-free.
Activation: without models.NAME.cards and without rank-devices the grouping is the stock 2.6.0 partition and the stock messages (unchanged behaviour). With either, the cards are one group in the listed order, as before 2.6.0; the explicit-list path is exercised by the Gate E qwen27b-tp3-q8 start on the release that carries it. NOT demonstrated on a card yet.
Identity: unchanged behaviour for any model that names neither cards: nor rank-devices, by construction (the overload returns the stock partition). No identity run exists.
A/B: none. Promoted at the owner's direction (2026-12-07, rad0083 precedent) with the release gate (Gate E qwen27b-tp3-q8 must start; flashnext layout must stay 193 s) in place of an on-card A/B; the owner accepts the risk.
