# GLM11 M0 repeated for the int8 head-128 attention rows, after #3523

M0's attention group (docs/evidence/2026-12-23-glm11-m0) run again on a build that has #3523, one 7900 XTX, two passes. `ratio` is the other
row's time over ours.

- `attn_prefill_h128_gqa16_i8_bc` and `attn_decode_h128_gqa16_i8_bc` against libr3d's rows of the same name: the same speed (median ratio 0.99 and
  1.00; ours is upstream's kernel). Ours stays for accuracy: without O_FOLDQ (docs/evidence/2026-12-23-h128-i8-upstream).
- The gqa-8 decode, prefill and query rows against libr3d's int8 window row: ours is faster at the listed steps; the window row's worst error is
  lower, as in M0.

| our row | takes over | points | ratio min / median / max | steps where ours is faster | worst error ours / other | failed checks (other) |
|---|---|---|---|---|---|---|
| attn_decode_h128_gqa16_i8_bc | libr3d:attn_decode_h128_gqa16_i8 | 12 | 0.99 / 1.00 / 1.06 | 2, 8 | 2.6e-03 / 2.7e-03 | 0 |
| attn_decode_h128_gqa16_i8_bc | libr3d:attn_prefill_h128_gqa16_i8 | 12 | 0.67 / 0.95 / 1.25 | 9, 10, 11, 16 | 3.0e-03 / 2.8e-03 | 0 |
| attn_decode_h128_gqa4_bf16kv_bc | libr3d:attn_decode_h128_gqa4_bf16kv | 9 | 0.70 / 0.76 / 0.86 | - | 2.2e-03 / 2.3e-03 | 0 |
| attn_decode_h128_gqa4_fp8kv_bc | libr3d:attn_paged_fp8_decode | 21 | 2.16 / 16.74 / 131.79 | 1, 2, 4, 8 | 2.3e-03 / 1.4e-04 | 0 |
| attn_decode_h128_gqa8_i8_bc | libr3d:attn_window_h128_gqa8_i8kv | 12 | 2.28 / 3.11 / 6.67 | 1, 2, 4, 8 | 2.6e-03 / 8.2e-04 | 0 |
| attn_decode_h128_gqa8w_i8_bc | libr3d:attn_decode_h128_gqa8w_i8 | 21 | 0.81 / 0.87 / 0.93 | - | 2.8e-03 / 2.8e-03 | 0 |
| attn_decode_h256_gqa6_bf16kv_bc | libr3d:attn_decode_h256_gqa6_bf16kv | 18 | 0.28 / 0.46 / 0.64 | - | 2.3e-03 / 2.3e-03 | 0 |
| attn_decode_h256_gqa8_bs4_i8_bc | libr3d:attn_decode_h256_gqa8_bs4_i8 | 12 | 0.47 / 0.63 / 0.75 | - | 2.9e-03 / 3.1e-03 | 0 |
| attn_prefill_h128_gqa16_i8_bc | libr3d:attn_prefill_h128_gqa16_i8 | 25 | 0.97 / 0.99 / 1.02 | 17, 34 | 2.4e-03 / 2.5e-03 | 0 |
| attn_prefill_h128_gqa8_i8_bc | libr3d:attn_window_h128_gqa8_i8kv | 25 | 0.74 / 1.80 / 9.83 | 17, 34, 68, 136, 272, 544, 2176, 4096 | 2.5e-03 / 1.3e-03 | 0 |
| attn_prefill_h128_gqa8w_i8_bc | libr3d:attn_window_h128_gqa8_i8kv | 25 | 0.08 / 0.57 / 1.10 | 17, 34, 2176 | 2.3e-03 / 1.2e-03 | 0 |
| attn_prefill_h256_gqa6_bf16kv_bc | libr3d:attn_prefill_h256_gqa6_bf16kv | 31 | 0.50 / 0.94 / 1.89 | 34, 68, 136, 272, 544, 1088 | 2.1e-03 / 2.1e-03 | 0 |
| attn_prefill_h256_gqa8_bs4_i8_bc | libr3d:attn_prefill_h256_gqa8_bs4_i8 | 37 | 0.35 / 0.53 / 1.34 | 34, 272, 544 | 2.3e-03 / 2.4e-03 | 0 |
| attn_qrow_h128_gqa8_i8_bc | libr3d:attn_window_h128_gqa8_i8kv | 24 | 2.33 / 2.88 / 4.68 | 9, 10, 11, 16 | 2.7e-03 / 2.0e-04 | 0 |
| attn_window_h128_gqa16_i8kv_bc | libr3d:attn_window_h128_gqa16_i8kv | 49 | 0.81 / 0.99 / 1.09 | 1, 2, 4, 9, 17 | 6.9e-04 / 9.9e-04 | 0 |
