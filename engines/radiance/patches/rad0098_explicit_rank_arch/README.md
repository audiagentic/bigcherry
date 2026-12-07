# rad0098_explicit_rank_arch

**Status:** untested
**Plan item:** RUM38

## Why

Release 2060.0.0 (Radiance 2.6.0) failed Gate E on `qwen27b-tp3-q8`: `models.qwen27b: tp 3 needs 3 cards of one architecture; at most 2 share an architecture among 0,1,2`. Upstream 2.6.0 groups candidate cards by architecture in `core/fleet/fleet.cpp` and refuses a tensor-parallel group that does not fit one group. Mixed worlds are a BigCherry layout, selected by an explicit ordered rank list (`--rank-devices`, rad0016; a managed start binds it from the admitted engine devices when the world holds more than one card type).

## What

`Fleet::group_by_arch(cards, cfg)`: with `cfg.rank_devices` set, the cards are one group; otherwise the stock partition. The four sites call it with the model's config:

| site | stock behaviour | with an explicit rank list |
|---|---|---|
| `choose_cards` | groups smaller than tp erased, first group used | all cards one group, as in 2.5.0 |
| restore after park | eligible cards counted per architecture | counted as one group |
| reload validation | `tp needs N cards of one architecture` | tp against the card count |
| startup validation (`Fleet::run`, returns 2) | same refusal | tp against the card count |

Not changed: the engine's own device check (`Engine::start`, rad0016's admission of the explicit list), the messages, and any model without `rank_devices`.

## Verification (card-free)

`tools/tests/patch/test_rad0098_explicit_rank_arch.py`: composed on the pinned tree after rad0016, applies, replays as already-applied, refuses each missing, duplicated or drifted anchor atomically; the composed `fleet.cpp` passes a syntax-only compile. Gate E on cards is the qualification.
