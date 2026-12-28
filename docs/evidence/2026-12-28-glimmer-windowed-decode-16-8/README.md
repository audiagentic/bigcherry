# Glimmer windowed decode in 16/8 on the R9700 (RUM71)

`attn_decode_h128_gqa16w_b16i8kv_bc` (libr4d-bc) runs Glimmer's sliding-window layers at `q_len <= 16` on the
matrix-core decode kernel. Before it, `attn_window_h128_gqa16_b16i8kv_bc` served those heights with scalar code. The
idea, the sixteen-wave height and the segment law follow Erik Andersen's int8 and bf16 rows
(`ErikBAndersen/radiance`, `pr-glimmer-windecode` 18998ce49, Apache-2.0). Measured 28 December 2026.

## Kernel, one R9700, one KV head, window 2048, one sequence

89 cases (query length 1 to 16, context 15 to 262,144) against a double-precision host reference on the same stored
cache, six query rows sampled a case. Relative L2 error: about 1.65e-3 for the window row and 1.73e-3 for the new row,
a few percent higher in most cases and at the level of bf16 output rounding. No threshold is set for this harness.

Median of nine launches, microseconds (window row -> new row):

| query rows | context 16,384 | context 262,144 |
|---|---|---|
| 1 | 36.2 -> 18.3 | 31.2 -> 16.6 |
| 4 | 44.2 -> 19.3 | 92.0 -> 34.3 |
| 8 | 56.0 -> 22.3 | 118.4 -> 38.6 |
| 16 | 85.3 -> 29.1 | 186.9 -> 52.7 |

The new row was faster at all 20 timed points (1.3 to 5.9 times). One timing run.

## Served, production layout `glimmer15-tp3-iq8r-bf16i8`, three cards

Two starts with each library, alternating; three prompts of about 28,500 tokens with a code word and three 300-token
counting replies a start. Both libraries answered 6 of 6 in every start, the replies were identical across all four
starts, and no fault line appeared. The 300-token reply ran at 337.6 to 338.2 tok/s without the row and 346.1 to
346.5 tok/s with it (+2.5 %), one stream. The R9700 rank's receipt counts 52 more bands from libr4d-bc with the row;
no kernel trace was taken.

Not measured: several clients, a long reply on real text, KL against a reference, more than one sequence or a
non-causal mask (the row serves causal only).
