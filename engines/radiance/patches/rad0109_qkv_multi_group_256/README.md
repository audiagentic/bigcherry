# rad0109_qkv_multi_group_256

**Status:** untested

## Summary

The attention blocks (and the DFlash2 drafter) fuse a layer's q (or q|gate), k and v int8 projections into one `gemm_nt_q_multi` launch, but only at scale group 128. IQ8R uses group 256, so its layers issue three launches. This patch lets the guards and the op take the activation pair's group (128 or 256). The group-256 row itself is libr3d-bc's `gemm_iq8r_multi_m16_bc` (a new row over libr4d's own K-parallel body at a 256 scale block, so each slice's bytes are the single projection's).

## Outcome

Untested. Not exercised on a card: byte identity of the q, k, v outputs against the separate launches, and the time per attention layer, are open.

## Detail

- Where no library has a group-256 row (libr4d on the R9700), the op does not resolve and the three projections stay declared as before.
- The drafter's group is its own `act_g8`; only a drafter whose pair is already at that group fuses.
