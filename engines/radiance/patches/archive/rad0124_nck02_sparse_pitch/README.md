# rad0124_nck02_sparse_pitch

**Status:** evaluated
**Plan item:** NCK02

## Summary

Size the sparse score plane for the block table padding used near the context limit.

## Outcome

An isolated R9700 build completed a cold 262142-token input and one output at a 262144 limit.
See docs/evidence/2026-12-21-nck02-tp1-control. Keep the patch opt-in during qualification.

## Detail

The scheduler reserves an extra page. Keep the equal-pitch guard and the 256 MiB
score budget by computing both dimensions from the padded width.
