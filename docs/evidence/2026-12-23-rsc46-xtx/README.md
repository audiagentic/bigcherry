# RSC46 · Qwen4 packed cache on two XTX cards

## Device selection

The private build used the step 2 Radiance 2.12.1 build a760deb1.
I recompiled the two host tables and relinked libr3d-bc with the same
device objects. Both runs used the same host declaration tool and model
weights. The tool set the cache to RAD_U8 with RAD_KVQ_B16I8, four
sequences, 262,144 context, three speculative tokens, two ranks, 128
experts per rank and peer access off. These are the settings of
qwen4-tp2-xtx-iq8r with only the cache changed to bf16_i8.

| Missing device bands | Rank 0 | Rank 1 |
| --- | ---: | ---: |
| Original library | 40 | 40 |
| With packed descriptors | 0 | 0 |

The following counts are per rank from the device selection lines in the
declaration. Each rank gave the same result. They count available bands.
Only a served run can establish which ones execute.

| Selected row in libr3d-bc | Bands per rank |
| --- | ---: |
| attn_prefill_h256_gqa8_bs4_b16i8_bc | 30 |
| attn_decode_h256_gqa8_bs4_b16i8_bc | 10 |
| attn_decode_ghq_h256_gqa8_bs4_b16i8_bc | 10 |
| kv_store_b16i8_bc | 10 |
| qk_norm_rope_gate_kv_store_b16i8_bc | 10 |
| attn_decode_h128_gqa8w_i8_bc (drafter) | 1 |

## Descriptor checks

The built registry grew from 107 to 112 rows. The 107 previous answers
were unchanged. The attention fixture comes from the composed libr4d
descriptors. For the stores the test takes the page-16 descriptors and
changes the name, shape label and block size to page 4. Both tests mutate
the page size and cache type independently on every added row.

The descriptor, built registry and shadow checks passed (24 tests).
None of these five additions shadows a same-named upstream XTX row.
The shadow inventory remains unchanged. The shipped graph fixture still
describes the shipped int8 configuration.
