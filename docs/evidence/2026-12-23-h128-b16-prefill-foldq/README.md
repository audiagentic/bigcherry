# 16/8 prefill at head_dim 128 without folding the softmax scale into the query

`attn_prefill_h128_gqa16_b16i8_bc` (GLM11), one 7900 XTX (gfx1100), unit harness: seeded packed cache, double-precision reference on sampled query
rows, the plugin built with and without `O_FOLDQ`, three runs (`unit.csv`). Without it: relative L2 error lower in all eight cases (0.1 to 6.1 %),
maximum error equal or lower, time within 2 %. Output bytes differ.
