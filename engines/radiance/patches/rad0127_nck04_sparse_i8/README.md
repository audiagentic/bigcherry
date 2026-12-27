# rad0127_nck04_sparse_i8

**Status:** validated
**Plan item:** NCK04/NCK25

## Summary

Use the ABI44 BF16-key and INT8-value writer for the sparse Nano trunk. Expand eight signed values per lane before the existing BF16 WMMA product. Keep the draft core in BF16 and reuse the FP8 index group.

## Outcome

Serving includes the packed sparse reader. The NemoChonk layout selects it on the R9700. See [NCK25 measurements](../../../../docs/evidence/2026-12-27-nck25/README.md).

## Detail

Select bf16_i8 at TP1 or owned TP3, 16 query heads on the R9700, head dimension 256 and page size 16. The 784-byte row includes eight FP16 scales. Compare against the same build with BF16. The packed reader also handles verify and prefill. See docs/guides/RADIANCE_EXTENSIONS.md.

### Promotion record

Tier: profile-evidence

Model: NemoChonk Nano IQ8R with sparse BF16 keys and INT8 values on gfx1201 and two gfx1100 dense ranks.
Mechanics: Built the 2.13.0 chain with rad0127 and passed 145 sparse cases. See docs/evidence/2026-12-27-nck25/README.md.
Activation: Rank 2 issued packed sparse attention and cache stores at all eight trunk sites. Draft attention remained BF16.
Identity: Against rounded BF16, 7104 positions matched exactly. Both paired quality intervals included zero on short and long sets against native weights.
A/B: At 164/164/184 and 1048576 requested tokens, BF16 to 16/8 reduced R9700 KV from 10.23 to 8.36 GiB. Mean T0 tokens/s at 1, 4 and 8 clients changed from 197/430/638 to 193/424/649. Cold prompt speed changed from 4116 to 4043 tokens/s.
