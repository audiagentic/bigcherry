# int8-KV head-128 attention on gfx1100 with libr3d's kernels, without O_FOLDQ

Three libr3d-bc rows now launch libr3d's kernels (this card's upstream source, included unchanged) without `O_FOLDQ`, which folds the softmax
scale into the query before the matrix step: `attn_prefill_h128_gqa16_i8_bc`, `attn_decode_h128_gqa16_i8_bc` (verify widths up to 8; wider ones keep
the previous kernel) and `attn_decode_h128_gqa8_i8_bc`.

One 7900 XTX, unit harness with seeded inputs, installed 2.12.0 libr3d-bc (2120.5.0) against the build of this change, three alternating rounds
(`unit.csv`, median time). In all 24 cases relative L2 error against the exact reference is lower (0.2 to 25.6 %), the maximum error is equal or
lower, and time is lower (7 to 71 %). Output bytes differ.

The units that built the previous kernels stay: they also build the 16/8 and bf16 rows.
