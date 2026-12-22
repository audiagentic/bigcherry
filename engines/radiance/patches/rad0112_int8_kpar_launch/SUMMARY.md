# rad0112_int8_kpar_launch

**Status:** validated
**Plan item:** none

## Summary

Uses fewer waves a SIMD and cached activation loads on gfx1201 int8 K-parallel rows.

## Outcome

Recovers decode time on scratch builds of 2.11.0; remeasure without the chain rule.

## Detail

- IQ8R's 33 to 64 row tiles no longer spill registers (docs/evidence/2026-12-22-iq8r-kpar-spill-gfx1201).
- Int8 K-parallel launch rows for gfx1201 (waves a SIMD, cached activation loads); the patch source and its measurement are in the package.
