# rad0127_nck04_sparse_i8

**Status:** untested
**Plan item:** NCK04

## Summary

Use the ABI44 BF16-key and INT8-value writer for the sparse Nano trunk. Expand eight signed values per lane before the existing BF16 WMMA product. Keep the draft core in BF16 and reuse the FP8 index group.

## Outcome

Opt-in nck04-sparse-i8 experiment only. Device qualification pending.

## Detail

Apply above nck06-tp3. Select bf16_i8 at TP1 or owned TP3, 16 query heads on the R9700, head dimension 256 and page size 16. The 784-byte row includes eight FP16 scales. Compare against the same build with BF16. The packed reader also handles verify and prefill. See docs/guides/RADIANCE_EXTENSIONS.md.
