# RCS29 S07: moe_iqr rows served from libr3d-bc, Qwen4 IQR-V4 ABBA (2026-12-07)

Config `qwen4-tp2-xtx-iq4r` (tp 2 on the two 7900 XTX, `libbciqr,libr3d-bc,libr3,libr3moe,libref`), run directly with `radiance --config`
(host-pool-mib 45056 in the model section), speculation 3. Arm A: libr3d-bc built from main (libr3 serves `moe_gemm_iqr`); arm B: libr3d-bc
of this PR (serves `moe_gemm_iqr_bc`). Order A B B A, one server start each, <models-root>/qwen4-35B-A3B/rad/qwen4-35b-a3b-iq4r-v4-df2.rad.

Rows issued, from `debug-graph` prints (one startup each, nothing served): arm A `moe_gemm_iqr (libr3)` x2, arm B `moe_gemm_iqr_bc
(libr3d-bc)` x2; the other selected rows are the same in both (libbciqr IQR GEMMs, libr3d-bc int8 GEMMs).

Capture: `decode_logprobs.py capture`, 8 prompts x 96 tokens, greedy top-20.

| run | text sha256 (all 8 prompts, first 12) | drafter accepted / drafted | mean per-request tok/s |
|---|---|---|---|
| A1 | 30b57ef0891e | 501 / 822 | 253.0 |
| B1 | 30b57ef0891e | 501 / 822 | 253.0 |
| B2 | 30b57ef0891e | 501 / 822 | 253.1 |
| A2 | 30b57ef0891e | 501 / 822 | 253.1 |

A1 vs B1, A1 vs A2, B1 vs B2: top-1 agreement 100.00 percent over 768 shared tokens, KL mean/max 0, no divergence on any prompt. Decode speed is
level (253.0 vs 253.1 tok/s). Card-free: the moe_iqr unit's gfx1100 asm is identical to libr3's build; the run-map kernel body matches libr4d's up
to labels.
