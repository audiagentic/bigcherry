# rad0119_qsa_score_row_libr3d

**Status:** validated
**Plan item:** none

## Summary

The sparse-attention scoring op resolves to the tuned library row again, as in 2.9.0, instead of the generic fallback row added in 2.11.0.

## Outcome

Qwen4 prefill at 120K reached 5,514 tok/s against 4,205 without this patch. At 40K it reached 5,688 against 5,110 tok/s. See the single interleaved runs in the [promotion record](evidence/promotion.json). The generic library precedes libr3d in the XTX lists. Recheck selection after KSR05 step 2.

## Detail

- The generic row accepts up to 8 heads and is listed ahead of the tuned library for gfx11, so it wins selection.
