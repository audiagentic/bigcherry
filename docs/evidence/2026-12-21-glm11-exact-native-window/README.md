# GLM11: native gfx1100 form of the Glimmer sliding-window prefill kernel (libr3d-bc)

Row: `attn_window_h128_gqa16_i8kv_bc` (the 2048-token window layers on two ranks, int8 KV), the WMMA prefill kernel. The kernel's own algorithm is kept; only the
operand and accumulator conversions of the gfx11 shim are removed. `attn_native=0` returns to the shim form. The scalar (decode) kernel is unchanged.

## Unit harness (`components/libr3d-bc/harness/attn_bytes.cpp`, one XTX, 2026-12-21)

Output is byte-identical to the shim on every case at window 2048 and at window 512, with the same error against the double-precision reference.

| q_len | ctx | window 2048 ms (shim, native) | window 512 ms (shim, native) |
|---|---|---|---|
| 1373 | 1373 | 1.08, 0.89 | 0.82, 0.58 |
| 1373 | 32768 | 1.70, 1.33 | 0.76, 0.59 |
| 2048 | 2048 | 1.60, 1.30 | 1.00, 0.81 |
| 2048 | 32768 | 2.17, 1.69 | 0.94, 0.75 |
| 2048 | 131072 | 2.14, 1.66 | 0.89, 0.72 |

Cases with 16 or 37 query rows take the scalar kernel and do not change.

## Serving check

Passed, 2026-12-21 to 22 (AEDT). Muse Glimmer IQ8R, int8 KV, two 7900 XTX (tensor parallel 2), one server at a time: `shim` is main's build, `exact` is the same with the
native window row.

| Measure | shim | exact |
|---|---|---|
| Greedy output, 5 prompts (11 to 110526 tokens): text, tokens and logprobs | reference | identical |
| Prefill at 32K (33731 tokens) | 1616 tok/s | 1649 tok/s |
| Prefill at 128K (140831 tokens) | 1731 tok/s | 1764 tok/s |
| 260116-token session, needle found by both | 217.3 s | 213.6 s |
| GPU fault lines | 0 | 0 |

The gain at serving level is about 2 %.
