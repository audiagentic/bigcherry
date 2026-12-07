# RCS29 S08d: Qwen4 gqa-8, 4-token-page attention rows in libr3d-bc (card-free asm identity and a Qwen4 served ABBA)

Model: <models-root>/qwen4-35B-A3B/rad/qwen4-35b-a3b-iq4r-v4-df2.rad, config qwen4-tp2-xtx-iq4r (tp 2 on the two 7900 XTX, kernels libbciqr,libr3d-bc,libr3,libr3moe,libref, kv i8, speculation 3, host-pool-mib 45056)
A: libr3d-bc built from main (c. S08b merged; libr3 serves the gqa-8 attention rows)
B: libr3d-bc of this change (16 rows of r4d_attn_paged_h256_gqa8_bs4 through units/attn8.hip, libr4d's fusion hooks r4d_fuse.cpp unchanged, tAttnSplit owned)
Tree: <work-root>/sources/b28e32b507756a5c4ab93ecf96c613f0 (upstream 63965a4e, patched), libr3 baseline configured against the same tree for gfx1100.

## Card-free

The unit has no rewrite block in libr3 (no rw file names it; unit-sharing lists only patches): libr4d's text through the shim, nothing else. Device code of the unit, libr3's build against libr3d-bc's (labels and cuid normalised): 108 kernels, body, descriptor and metadata identical. Host code: 204 functions, 200 identical; the other four are module constructor, destructor, fat-binary wrapper and cuid. The plugin exports the same 11 rad_* symbols; undefined symbols of the unit (r4d_cfg_split, r4d_dispatch_cap/log/n) are defined in r4d_cfg.cpp and hc_host.cpp. Rows: 16 (prefill, decode, decode_gq, decode_ghq for bf16kv, i8, i4r, i6r), all 23 descriptor fields equal libr4d's after macro expansion, the tunable table (key, values, default, doc, count) equal, concurrent 1 for all, chain 2 for the four plain decode rows only (libr4d's kChained; the gated forms are in neither the chain list nor its opt-in list), the answers read from the built plugin through rad_kernel_concurrent / rad_kernel_chain.

## Served (2026-12-08, gpu0+gpu1, one lease, about 6 minutes)

Rows issued, from the debug-graph print of arm B (one startup, nothing served): attn_prefill_h256_gqa8_bs4_i8_bc (libr3d-bc, prio 60, q_len <= 2048), attn_decode_h256_gqa8_bs4_i8_bc (libr3d-bc, prio 70, q_len <= 8, chain=1), attn_decode_ghq_h256_gqa8_bs4_i8_bc (libr3d-bc, prio 70, always); the arm A graph names the same rows from libr3.

Order A1 B1 B2 A2, one start each (20 s to healthy). Capture: decode_logprobs.py, 8 prompts x 96 tokens greedy top-20; prefill TTFT and decode rate from the server's own request lines (prompt 2.8k and 9.7k tokens, 24 generated).

| run | text sha256 (all prompts, first 12) | tokens | capture decode tok/s | TTFT 2.8k tokens (two prompts) | TTFT 9.7k tokens (two prompts) |
|---|---|---|---|---|---|
| A1 | 85a26ed34502 | 768 | 253.0 | 0.64 / 0.63 s | 2.15 / 2.16 s |
| B1 | 85a26ed34502 | 768 | 253.1 | 0.64 / 0.64 s | 2.15 / 2.16 s |
| B2 | 85a26ed34502 | 768 | 253.1 | 0.65 / 0.64 s | 2.14 / 2.16 s |
| A2 | 85a26ed34502 | 768 | 253.0 | 0.64 / 0.64 s | 2.15 / 2.17 s |

A1 vs B1, A1 vs A2, B1 vs B2: KL mean/max 0, no divergence on any prompt, top-1 agreement 100 percent. Decode of the long prompts (24 tokens after 2.8k and 9.7k tokens) 205/208 and 203/204 tok/s in every arm. The chain flag of the plain decode row is the one libr3's row carried (S06's chain-flag regression, -5.5 percent when chain was 0, is covered: decode tok/s is level at 253.0 against 253.1).

Coverage of the served window: the graph selected three of the sixteen rows (i8 prefill, i8 decode, i8 ghq decode). The other 13 (bf16kv, i4r and i6r rows, and the decode_gq fusion row) were not selected in any served graph and rest on the asm identity, the descriptor-field and tunable tests, and the built-plugin test (callbacks present, concurrent/chain/collective answers and numeric priorities read from the .so, and the same answers read from libr3's own registry).

No attn_native flip: these rows read no setting (the gqa-8 launches carry no launch-site block).
