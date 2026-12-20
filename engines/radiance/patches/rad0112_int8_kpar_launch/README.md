# rad0112_int8_kpar_launch

**Status:** untested

## Summary

Int8 K-parallel GEMM launch settings in libr4d: chain whenever asked (to 64 rows); on gfx1201, fewer waves a SIMD on the
one- and two-token-tile and gated rows, and cached activation loads. None changes arithmetic.

## Outcome

Measured on scratch builds of 2.11.0 with Qwen 27B on three ranks, single runs: at or above the previous release on one
and eight requests. A hang soak with the chain rule is open.

## Detail

- libr3d-bc is composed from the patched source, so the chain rule reaches the gfx11 cards too.
- Waves and loads change for gfx1201 only; no other architecture was measured.
