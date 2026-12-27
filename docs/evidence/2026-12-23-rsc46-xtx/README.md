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

## Single-XTX checks

Each store wrote 40 head rows through reversed slots. Both produced
bit-identical keys against their respective inputs (normalized keys for
the fused store). The largest value error reported was 0.500 code for
each store.

The first attention run sampled two sequences, reversed pages and a
partial final page. Both formats used a double-precision softmax reference
over their decoded cache. Packed prefill and plain decode had maximum
relative L2 errors of 0.001784 and 0.001897 respectively (rounded up).
The gated runs used nonzero sigmoid inputs and checked the rotated output
codes against the returned scales.

| Gated query length | Context | int8 relative L2 | Packed relative L2 |
| ---: | ---: | ---: | ---: |
| 1 | 7 | 0.0029361 | 0.0028448 |
| 2 | 53 | 0.0028945 | 0.0029570 |
| 4 | 129 | 0.0029328 | 0.0029435 |
| 8 | 4099 | 0.0029737 | 0.0029694 |

Lengths 2 and 4 missed the paired criterion in this run. The generator
drew different numbers of random values for the two layouts, changing
the query as well as the decoded cache. The matched control draws one
integer key and value per element and scales both by 1/128, exactly
representable in both formats. It uses identical queries and gates and
keeps the same reference and acceptance rule.

All 12 matched pairs gave identical output hashes and identical reported
relative L2 errors. The maximum error was 0.0017276 for prefill,
0.0017893 for decode and 0.0028810 for gated decode. The gated rows
pass by matching the int8 control. This check isolates layout handling
on exactly representable values. It does not establish model accuracy
when key rounding differs between cache formats.

## Eight sessions sharing 1,048,576 cache tokens

The revised declaration set max-model-len and kv-cache-tokens to
1,048,576 and max-num-seqs to 8. The model rejected 4,096 batched tokens
on the original and modified libraries before row selection. At this
context, 4,096 query rows times 262,144 compressed blocks need 4 GiB
of float scores. The Qwen4 declaration allows 512 Mi elements (2 GiB).

At 2,048 batched tokens both ranks declared successfully. Missing device
bands again fell from 40 to zero per rank. Both ranks selected all five
packed rows and the int8 drafter. This batch size is a private test
setting. No shipped configuration changed.
