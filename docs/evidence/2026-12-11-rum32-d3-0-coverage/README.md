# RUM32 D3-0: libr3d-bc rows against pristine libr3d, from the shipped graphs (card-free, 2026-12-11)

`tools/lab/radiance/d3_coverage.py <libr3d-bc.so> <libr3d.so>` reads both plugins' registered rows and constraints and checks them against the recorded
bands of `tools/tests/release/fixtures/shipped_graph_selections.json` (14 gfx1100-reaching configs) and the helper selections. Run on the installed
`<work-root>/installed-radiance/releases/bc-radiance-2090.3.1` (libr3d-bc 133 rows, libr3d 245 rows), no card. `matrix.json` is the full result.

"Covers" is constraints only: a row CAN serve the band. It says nothing about equal output or speed (D3-1: stock HC is 1.14-1.36x slower at M1-4, the
N2048 K6144 quant GEMM 1.17x), so every "redundant" row below still needs the harness before it is removed.

| class | rows | meaning |
|---|---:|---|
| needed | 17 | a shipped band is covered by the -bc row and by no libr3d row: keep (or move upstream) |
| redundant candidate | 65 | every shipped band the -bc row covers, a libr3d row covers too: candidate to delete after kbench equality and a no-regression timing |
| unreached | 51 | no shipped band and no helper selection reaches it: delete, or keep only with a named consumer |

Needed rows: attn decode `h128_gqa8w_i8`, `h256_gqa12_fp8kv`, `h256_gqa6_b16i8`, `h256_gqa6_fp8kv`; attn prefill `gqa12_fp8kv`, `gqa6_b16i8`, `gqa6_fp8{_pv8,_qk8,_qk8pv8,kv}`;
`attn_decode_gq_gqa12_fp8kv`, `gate_quant_fp8`, `gated_had_quant_fp8`, `had_quant_act_fp8`, `kv_store_fp8`, `kv_store_page16_b16i8`,
`qk_norm_rope_gate_kv_store_page16_b16i8`. Ops libr3d has no row for at all: `attn_paged_gate_quant` (gq), `gate_quant_fp8`, `gemm_nt_q_multi`.
Unreached: 26 `attn_paged` rows, the `attn_paged_qrow`/`_tree` rows, `moe_gemm_q_mod4`, four `gemm_nt_q` rows (fp8a8, rb8/rb32) and others (see `matrix.json`).
The DeepSeek rows of #2693 are not in the 2090.3.1 build and count as needed (stock libr3d has none).
