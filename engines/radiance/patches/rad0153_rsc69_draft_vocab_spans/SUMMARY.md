# Draft head spans for uneven vocabulary shards

**Status:** validated
**Plan item:** RSC69

## Summary

Let the drafter rescore candidates with the exact head when tensor-parallel ranks hold unequal, tile-aligned vocabulary spans.

## Outcome

Three ranks rescore the drafter's candidates with the exact head; first-guess acceptance is back at the two-card level.

## Detail

[Card evidence](../../../../docs/evidence/2026-12-30-qwen4-three-cards/README.md) and the package README.
