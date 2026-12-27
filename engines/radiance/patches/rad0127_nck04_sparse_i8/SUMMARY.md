# rad0127_nck04_sparse_i8

**Status:** validated
**Plan items:** NCK04, NCK25

## Summary

Use the ABI44 BF16-key and INT8-value writer for the sparse Nano trunk. Expand eight signed values per lane before the existing BF16 WMMA product. Keep the draft core in BF16 and reuse the FP8 index group.

## Outcome

Serving includes the packed sparse reader. The NemoChonk layout selects it on the R9700. See [NCK25 measurements](../../../../docs/evidence/2026-12-27-nck25/README.md).

## Detail

Select bf16_i8 at TP1 or owned TP3, 16 query heads on the R9700, head dimension 256 and page size 16. The 784-byte row includes eight FP16 scales. Compare against the same build with BF16. The packed reader also handles verify and prefill. See docs/guides/RADIANCE_EXTENSIONS.md.
