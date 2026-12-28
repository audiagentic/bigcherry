# rad0099_allow_mixed_arch

**Status:** untested
**Plan item:** RUM38

## Summary

`--allow-mixed-arch` lets the planner build a tensor-parallel group across GPU architectures when the config names neither `cards:` nor `--rank-devices`. Default off.

## Outcome

Experimental and host-tested; no card run. Production membership needs promotion.

Use the `allow-mixed-arch` experiment with the `radiance` source. The source already supplies rad0016 and rad0098. The experiment adds only rad0099.

## Detail

Adds `Config::allow_mixed_arch` and the `--allow-mixed-arch` flag (core/rad_core.h, core/config.cpp) and makes the two decision points rad0098 introduced in `core/fleet/fleet.cpp` honour it: the grouping (`group_by_arch(cards, entry)` is one group when the flag is on) and the explicit rank list filled from the chosen cards. Configs admitted for a tp 3 model whose cards are of two architectures:

| config | grouping |
|---|---|
| none of `cards:`, `--rank-devices`, `--allow-mixed-arch` | one-architecture partition (refused when no group has tp cards) |
| `cards:` | one group, listed order |
| `--rank-devices` | one group |
| `--allow-mixed-arch` | one group over the cards the planner may use |

Test: `engines/radiance/patches/rad0099_allow_mixed_arch/tests/test_rad0099_allow_mixed_arch.py` runs the composed grouping code on exactly these shapes.
