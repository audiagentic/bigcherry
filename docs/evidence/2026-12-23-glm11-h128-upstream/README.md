# GLM11: upstream libr3d's own h128 attention rows against ours (option (a))

One 7900 XTX (gfx1100), unit harness (seeded int8 cache, double-precision reference on sampled query rows), our `_bc` rows (libr4d's text through the shim,
built from main) against upstream libr3d's rows of the same geometry, three runs alternating the order, `results.csv`.

- Time: upstream is faster in all 24 cases: decode 5 to 43 %, prefill 17 to 71 %.
- Bytes: differ in 23 cases.
- Error (relative L2 against the reference): level within 0.3 % except long-context prefill, q 1373 / ctx 32768 +2.5 % and q 2048 / ctx 131072 +3.7 %; one
  maximum error is larger (q 2048 / ctx 32768, 1.26e-4 to 1.48e-4).

So the rows are not a replacement under the no-regression rule as written (error no larger); that is a decision, not taken here. Not covered: chained
forms, window, query-row, gqa 8, gqa8w prefill, and any serving run.
