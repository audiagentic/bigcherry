# GLM11: exact native gfx1100 form of the Glimmer global prefill attention (libr3d-bc)

Row: `attn_prefill_h128_gqa16_i8_bc` (global layers, int8 KV cache). Before: libr4d's kernel built through the gfx11 shim. After: the same kernel template in
its native form with `O_R3EXACT`. `attn_native=0` returns to the shim form. The sliding-window row stays on the shim.

## Why plain native differed

Against the shim output (global row, q_len 2048, ctx 131072), plain native differed in 12.8 % of elements (rel_l2 1.44e-3) by bf16 rounding steps.

| Form | Differing elements | ms |
|---|---|---|
| shim | 0 | 76.8 |
| native | 12.82 % | 28.8 |
| add-after accumulate | 0.62 % | 32.5 |
| key-order row sum | 12.82 % | 29.0 |
| add + key | 0.61 % | 32.5 to 33.0 |
| CONTIG k order (perm) | not recorded | 31.6 |
| add + perm | 0.04 % | 35.6 |
| add + key + perm (exact) | 0 | 35.8 |

Also 0 differing at ctx 32768 for the exact form.

## Final build, unit harness (`components/libr3d-bc/harness/attn_bytes.cpp`, one XTX)

All eight q_len/ctx cases are byte-identical to the shim (same hashes, same error against the double-precision reference).

| q_len | ctx | shim ms | exact ms |
|---|---|---|---|
| 16 | 64 | 0.093 | 0.055 |
| 16 | 4096 | 1.19 | 0.63 |
| 37 | 5000 | 1.80 | 1.11 |
| 1373 | 1373 | 0.90 | 0.53 |
| 1373 | 32768 | 18.9 | 8.9 |
| 2048 | 2048 | 1.32 | 0.82 |
| 2048 | 32768 | 19.6 | 9.5 |
| 2048 | 131072 | 76.9 | 35.4 |

## Sliding-window row

The prefill kernel with its window floor was tried as a native replacement and rejected: it is a different algorithm from the window kernel, so no variant
matched the shim (about 27 % of elements differ, rel_l2 2.1e-3), although it was about 2.4x faster. An exact native form of the window kernel is the next step.

## Serving check

TP2 on the two XTX through bc-serve, shim build then exact build (2026-12-21, AEDT). Greedy text, tokens and logprobs are IDENTICAL at all five prompts
(11, 3,254, 12,694, 35,827 and 110,526 tokens). The needle was found in every step of both arms; no GPU fault lines.

| Step | shim | exact |
|---|---|---|
| 32K cold prefill, tok/s | 1518 | 1615 |
| 128K cold prefill, tok/s | 1353 | 1733 |
| 260K-token session, s | 298.8 | 216.7 |
