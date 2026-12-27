# rad0116_kpar2_unchained_only

**Status:** validated
**Plan item:** none

## Summary

Use the paired-tile int8 kernel, which has no chained form, only when no chain is asked.

## Outcome

On real Qwen4 prompts, limiting the pair to unchained launches gave 221 tok/s against 211 tok/s. See the single interleaved runs in the [promotion record](evidence/promotion.json). Both libr3d-bc and libr4d-bc compile the change. The measured gain covers the XTX only.

## Detail

- Check the launch choice again on the next upstream pin.
