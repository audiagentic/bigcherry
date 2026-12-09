# rad0100_dflash2_fold_kv_rows

**Status:** validated
**Plan item:** RUM38

## Summary

Radiance 2.6.0's DFlash2 block began folding the k norm, rotary and cache store into one fused launch at head_dim 128. Fused rows at head_dim 128 exist for a bf16 or int8 cache only, so a drafter with an E4M3 cache was issued a fused op no device kernel serves, and the engine refused to start (`1 device band(s) resolved to no kernel: qkv_norm_rope_kv_store head_dim=128 ... kv_dtype=fp8_e4m3`). With this patch the fold at head_dim 128 is asked only for a cache dtype that has a row; otherwise the unfused chain serves it, as in Radiance 2.5.0.

## Outcome

Host-tested: patch mechanics and a bump guard that evaluates the composed fold condition against the pinned fused-row constraint tables (the unpatched source reproduces the refusal at head_dim 128 with fp8_e4m3). Not qualified on a card; Gate E on the release is the qualification.

## Detail

Keyed on the KV dtype the rows serve, not on a model or architecture. A fused head_dim-128 E4M3 row (own kernel) would let the fold apply there too; that is a later option once a harness can measure it.
