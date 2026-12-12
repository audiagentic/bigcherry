# RUM32 D3-0 recount against the current libr3d-bc (card-free, 2026-12-13)

`tools/lab/radiance/d3_coverage.py <libr3d-bc.so> <libr3d.so>` on the libr3d-bc built from current main and the shipped pristine libr3d (`matrix.json`), against
`tools/tests/release/fixtures/shipped_graph_selections.json` (14 gfx1100-reaching configs) and the helper selections. Same method as 2026-12-11-rum32-d3-0-coverage.

| | 2026-12-11 | now |
|---|---:|---:|
| libr3d-bc rows | 133 | 123 |
| needed (a band only the -bc row covers) | 16 | 16 |
| redundant candidate (stock libr3d covers every band the row covers) | 65 | 65 |
| unreached (no shipped band, no helper selection) | 51 | 40 |
| helper-only | 1 | 2 |

Since 2026-12-11: 49 rows left the table (D3-2b slice 1 and the later moves: the attn_decode/prefill/qrow/tree families, the fp8a8/i8a8 gemm rows and the mod4 MoE rows) and
38 DeepSeek rows were added (ds41, mhc, router_scored, ggml-native embed/gemm/logits/moe, quant/rope round-trips and others). All 39 DeepSeek-family rows count as unreached only
because the recorded graph fixture has no DeepSeek config; they are not dead. `moe_gemm_w4a8_bc` moved from unreached to helper-only.

Consequence: the redundant class is unchanged at 65, so the D3-2 substitution list is still the 2026-12-11 one; each still needs kbench equality and a no-regression
timing (D3-1: stock HC is 1.14-1.36x slower at M1-4, the N2048 K6144 quant GEMM 1.17x) before deletion. What blocks the recount from being final: a DeepSeek entry in
`shipped_graph_selections.json` (needs an engine declare of the DeepSeek container on a card, with the tool that records the fixture) so those rows get bands.

Needed rows: attn_decode_h128_gqa8w_i8_bc, attn_decode_h256_gqa12_fp8kv_bc, attn_decode_h256_gqa6_b16i8_bc, attn_decode_h256_gqa6_fp8kv_bc, attn_prefill_h256_gqa12_fp8kv_bc, attn_prefill_h256_gqa6_b16i8_bc, attn_prefill_h256_gqa6_fp8_pv8_bc, attn_prefill_h256_gqa6_fp8_qk8_bc, attn_prefill_h256_gqa6_fp8_qk8pv8_bc, attn_prefill_h256_gqa6_fp8kv_bc, attn_decode_gq_h256_gqa12_fp8kv_bc, gate_quant_fp8_bc, had_quant_act_fp8_bc, kv_store_fp8_bc, kv_store_page16_b16i8_bc, qk_norm_rope_gate_kv_store_page16_b16i8_bc.
Unreached, not DeepSeek: ar_twoshot_8rank_exact_host.
