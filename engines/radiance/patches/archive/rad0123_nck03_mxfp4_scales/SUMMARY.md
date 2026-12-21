# rad0123_nck03_mxfp4_scales

**Status:** evaluated
**Plan item:** NCK03

## Summary

Select the activation scale for each 32-element MXFP4 subgroup on gfx1100 and correct E8M0 code zero.

## Outcome

Opt-in only. The XTX group-32 error fell sharply. Strict BF16 parity remains open.
See docs/evidence/2026-12-21-nck02-tp1-control.

## Detail

The default group remains 128. Reject unknown groups and undersized scale planes before launching.
