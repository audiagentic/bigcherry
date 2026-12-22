# rad0112_int8_kpar_launch

**Status:** validated

## Summary

Int8 K-parallel GEMM launch settings in libr4d: on gfx1201, fewer waves a SIMD on the
one- and two-token-tile and gated rows, and cached activation loads. None changes arithmetic.

## Outcome

Measured on scratch builds of 2.11.0 with Qwen 27B on three ranks, single runs: at or above the previous release on one
and eight requests with the chain rule then in this patch, now in rad0113.

## Detail

- The chain rule that was here is covered by rad0113.
- Waves and loads change for gfx1201 only; no other architecture was measured.
- At the 256 scale group (IQ8R) the three- and four-token-tile rows take 6 and 5 waves, with the group's two units
  rolled for them. This replaces the 8 and 7 (upstream's counts, which this patch had kept): at those counts both rows
  spilled vector registers and ran up to 3.3 times slower. Output bytes do not change.
  docs/evidence/2026-12-22-iq8r-kpar-spill-gfx1201.
