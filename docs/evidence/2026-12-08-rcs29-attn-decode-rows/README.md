# RCS29 S08c: the remaining gqa-6/-4/-2/windowed decode, tree, query-row and page-16 attention rows in libr3d-bc

Model: <models-root>/qwen4-35B-A3B/rad/qwen4-35b-a3b-iq4r-v4-df2.rad, config qwen4-tp2-xtx-iq4r (tp 2 on the two 7900 XTX, kernels libbciqr,libr3d-bc,libr3,libr3moe,libref, kv i8)
A: libr3d-bc of main after S08d (libr3 serves these rows)
B: libr3d-bc of this change (28 rows, attn_decode_rows.cpp; four new unrewritten units attn_h128_gqa4, attn_h128_gqa2w, attn_h128_gqa8w, attn_h256_gqa2)
Tree: <work-root>/sources/b28e32b507756a5c4ab93ecf96c613f0 (upstream 63965a4e, patched)

## Scope finding

The 28 rows' launchers are defined by the gqa-6 unit built in S08a, but they dispatch to kernels of four other libr4d units that the plugin had not compiled (link failed on
r4d_attn_decode_h128_gqa4/gqa2w/gqa8w and h256_gqa2 kernels and their scratch sizes). Those four units are built here, libr4d's text through the same shim headers, no rewrite (libr3 has no block for any).

## Card-free

Device code, libr3's build against libr3d-bc's of the same unit (labels and cuid normalised), body, descriptor and metadata identical: h128_gqa4 44 kernels, h128_gqa2w 22, h128_gqa8w 22, h256_gqa2 58 (146 in all). Host code per unit: all functions identical except module constructor, destructor, fat-binary wrapper and cuid (3 differ, 1 to 4 added or dropped per unit, as for every earlier unit). The plugin exports the same 11 rad_* symbols. Rows: 28, all descriptor fields equal libr4d's after macro expansion, priorities read as integers from the built plugin, concurrent 1 for all, chain 2 for the 18 rows libr4d's kChained and the KV registry's BC_KV_CHAIN (bc_kv_rows.h) name, the first 13 being (gqa-6 fp8kv/i8/bf16kv decode, tree i8/bf16kv, gqa-4 h128 i8/bf16kv, gqa-2 i8/bf16kv, query-row decode and query-row tree i8/bf16kv) plus gqa-6 page-16 decode b16f8/b16i8/fp8v4/k6v4 and h128 gqa-4 fp8kv, and 0 for the other 10; the same answers, and priorities, equal those of libr3's own registry (reference plugin compare; it first failed on the five BC_KV_CHAIN rows, which the extracted-list test had missed, and now covers all 56 moved attention rows with no skips; run with RADIANCE_R4D_CHAIN_SKIP and R4D_ATTN_GQ_CHAIN unset, the normal admitted settings). The built plugin's attention rows are exactly the names of the owned tables.

## Served (2026-12-08, gpu0+gpu1, one lease, about 6 minutes)

Rows issued, debug-graph of arm B: attn_decode_h128_gqa8w_i8_bc (libr3d-bc, prio 70, q_len <= 4, window 2048 layers); the S08d rows are unchanged. The other 27 rows are selected by no served graph in Qwen4's config and rest on the card-free evidence above (S13 rehearsal list: gqa-6 page-16 rows and the gqa-6/-4/-2 decode rows by shipped config, attached in the S08e recon).

Order A1 B1 B2 A2, one start each. Capture: 8 prompts x 96 tokens greedy top-20; TTFT and decode from the server's request lines.

| run | text sha256 (first 12) | tokens | capture decode tok/s | TTFT 2.8k tokens | TTFT 9.7k tokens |
|---|---|---|---|---|---|
| A1 | 85a26ed34502 | 768 | 252.7 | 0.64 / 0.64 s | 2.15 / 2.16 s |
| B1 | 85a26ed34502 | 768 | 253.0 | 0.65 / 0.64 s | 2.15 / 2.16 s |
| B2 | 85a26ed34502 | 768 | 253.0 | 0.64 / 0.64 s | 2.14 / 2.16 s |
| A2 | 85a26ed34502 | 768 | 253.0 | 0.64 / 0.64 s | 2.15 / 2.16 s |

A1 vs B1, A1 vs A2, B1 vs B2: KL mean/max 0, no divergence. Decode after the long prompts 204-209 and 203-205 tok/s in every arm.
