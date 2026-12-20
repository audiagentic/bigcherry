# rad0112_int8_kpar_launch

**Status:** validated
**Plan item:** none

## Summary

Uses fewer waves a SIMD and cached activation loads on gfx1201 int8 K-parallel rows.

## Outcome

Recovers decode time on scratch builds of 2.11.0; remeasure without the chain rule.
