# rad0110_int8_kpar_launch

**Status:** untested
**Plan item:** none

## Summary

Chains int8 K-parallel launches to 64 rows and uses 8 waves a SIMD on gfx1201 for the wide-block one-tile row.

## Outcome

Recovers decode time on scratch builds of 2.11.0; hang soak open.
