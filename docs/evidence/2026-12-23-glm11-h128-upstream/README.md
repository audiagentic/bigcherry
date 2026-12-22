# GLM11: upstream libr3d's own h128 attention rows against ours (option (a))

One 7900 XTX (gfx1100), unit harness (seeded int8 cache, double-precision reference on sampled query rows), our `_bc` rows (libr4d's text through the shim,
built from main) against upstream libr3d's rows of the same geometry, three runs alternating the order, `results.csv`.

- Time: upstream is faster in all 24 cases: decode 5 to 43 %, prefill 17 to 71 %.
- Bytes: differ in 23 cases.
- Error (relative L2 against the reference): level within 0.3 % except long-context prefill, q 1373 / ctx 32768 +2.5 % and q 2048 / ctx 131072 +3.7 %; one
  maximum error is larger (q 2048 / ctx 32768, 1.26e-4 to 1.48e-4).

So the rows are not a replacement under the no-regression rule as written (error no larger); that is a decision, not taken here. Not covered: chained
forms, window, query-row, gqa 8, gqa8w prefill, and any serving run.

## Where the prefill error comes from (`prefill-options.csv`)

Upstream's prefill unit built as one-row plugins with one launch option removed each (the unchanged build reproduces `libr3d.so`'s bytes in all cases):

- without `O_FOLDQ` (8; the softmax scale folded into the query before the matrix step): relative L2 and maximum error are at or below ours in all
  eight cases (long context 1.70 to 1.72e-3 against our 1.98 to 2.01e-3), at upstream's speed.
- without `O_DOT2`: error higher than upstream's own in all cases; not the cause.
- without `O_F16`: does not compile for the int8 cache.

## The same option on our 16/8 prefill (`b16-prefill-foldq.csv`)

`attn_prefill_h128_gqa16_b16i8_bc` (the shipped two-XTX Glimmer row, exact native form) built with and without `O_FOLDQ`, one 7900 XTX, three runs:
without it the relative L2 error is lower in all eight cases (0.1 to 6.1 %), maximum error equal or lower, time within 2 %. Bytes differ. Not yet run in
serving.
