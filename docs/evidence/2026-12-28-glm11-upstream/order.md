# Library order on XTX

Saved rank-zero declarations. G is generic, R is libr3d, B is libr3d-bc. A plus means the op has issued=true in the graph. That flag does not establish which band ran. A dash means no selected band in the export. F uses the Flash-Next helper fixture only. N predates the cache change.

|Operation|Glimmer|Qwen4|NemoChonk|27B|Flash helper|
|---|---|---|---|---|---|
| attn_cross | — | — | — | — | — |
| attn_dense | G | G | — | G | — |
| gemm_nt | B, G, R | B, B+, R, R+ | B, B+, G, R, R+ | B, R | — |
| gemm_nt_bias | G | G | — | G | — |
| hc_enter | — | G+ | G+ | — | — |
| hc_read | — | B+ | — | — | — |
| hc_write | — | G | — | — | — |
| hc_write_read | — | B | — | — | — |
| kv_store | G | G | — | B | — |
| kv_store_streamed | — | — | — | — | — |
| lora_expand | — | — | — | — | — |
| moe_gather | — | B | — | — | moe_gather_bf16 |
| moe_gemm_q | — | B+ | B, B+ | — | moe_gemm_w4a8 |
| moe_gemm_q_mod4 | — | — | — | — | — |
| moe_scatter | — | G | — | — | — |
| qk_norm_rope | — | — | — | — | — |
| qk_norm_rope_gate_kv_store | — | G+ | — | B | — |
| qk_norm_rope_gate_kv_store_streamed | — | — | — | — | — |
| qsa_score | — | R | — | — | — |
| router_topk | — | G | — | — | — |

For Qwen4 text, check HC enter and write, router_topk and moe_scatter. R165/166 and R169/170 require i4r or i6r, so changing library order cannot select them for the recorded int8 cache. R339 already handles qsa_score. B currently shadows the HC read and write-read bands. Compare those directly with R432/434 if removing B. Vision uses separate bias GEMMs. H72 attention lacks a matching R row. Glimmer H96 has one. The old Qwen4 failure remains unattributed. Do not swap on this evidence alone.

## Order decision

Keep the present order for now. Three text operations get slower at prompt sizes in both passes. The December 7 wrong-output stretch has no proven cause. The historical bisect retained 40 displaced bands together. These independent CPU reference comparisons did not reproduce it and cannot test composition or helper traffic. A change in the global list would require further evidence including vision and the second rank.

The bench used saved dimensions with regenerated synthetic inputs, M = 1, 8, 16, 32, 64, 512, 2048. All 35 cases × two libraries × both orders passed the host reference, without skips or caps. The table gives device microseconds for the 2048-row case and the maximum relative L2 error across sizes. See [all points](order/check.tsv) and the [first](order/0.md) and [second](order/1.md) reports.

|Operation|Generic µs|RDNA3 µs|Max error generic / RDNA3|RDNA3 slower both orders|
|---|---|---|---|---|
|Qwen4 hc_enter|37.20 / 37.22|90.69 / 90.91|0 / 0|512, 2048|
|NemoChonk hc_enter|51.17 / 51.12|172.56 / 173.32|0 / 0|512, 2048|
|Qwen4 hc_write|77.81 / 77.39|128.00 / 132.07|0 / 0.000754|512, 2048|
|Qwen4 router_topk|5.58 / 5.58|8.64 / 8.60|0.000114 / 0.000114|2048|
|Qwen4 moe_scatter|11.82 / 11.67|11.27 / 11.18|0 / 0|None|

Both scatter implementations request 32,768 scratch bytes at 2048. The saved Qwen4 graph marks hc_enter issued. Other entries include possible paths, so no model-wide gain or loss follows from these totals.
