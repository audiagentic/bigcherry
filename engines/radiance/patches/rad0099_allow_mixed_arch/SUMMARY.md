# rad0099_allow_mixed_arch

**Status:** untested
**Plan item:** RUM38

## Summary

A documented option, `--allow-mixed-arch` (native model key `allow-mixed-arch`), default off. With it on, the fleet's planner may build one engine's tensor-parallel group across GPU architectures when the model's config names neither `cards:` nor `--rank-devices` (rad0098 already admits those two). Off, the planner keeps upstream's one-architecture rule.

## Outcome

Host-tested only: patch mechanics, a syntax check of the composed fleet and config sources, and a harness that runs the composed grouping code on every config shape. Needs rad0016 and rad0098. Not qualified on a card.

## Detail

The cards the planner picks are handed to the engine as an explicit rank list (the rad0016 path, which loads each rank's own architecture's code), exactly as rad0098 does for a `cards:` list. The option is declared in the serving contract (`/spec/processes/engine/device/allow_mixed_arch`, a switch like `no_cors`). Nothing keys on a model name, an architecture name or a card type.
