# rad0119_qsa_score_row_libr3d

**Status:** validated
**Plan item:** none

## Summary

The sparse-attention scoring op resolves to the tuned library row again, as in 2.9.0, instead of the generic fallback row added in 2.11.0.

## Outcome

Not measured.

## Detail

- The generic row accepts up to 8 heads and is listed ahead of the tuned library for gfx11, so it wins selection.
