# rad0110_int8_kpar_launch

**Status:** untested

## Summary

Two int8 K-parallel GEMM launch settings in libr4d: chain whenever asked (to 64 rows), and 8 waves a SIMD on gfx1201 for
the one-token-tile row at a scale block over 128. Neither changes arithmetic.

## Outcome

Measured on scratch builds of 2.11.0 with Qwen 27B on three ranks, single runs: the wave count alone took a decode step
from 23.72 to 22.24 ms. The 2.10.1 kernel reaches 21.53 ms; the rest of that difference is not yet explained. A hang soak
with the chain rule is open.

## Detail

- libr3d-bc is composed from the patched source, so the chain rule reaches the gfx11 cards too.
- The wave count is changed for gfx1201 only; no other architecture was measured.
