# RCS29 S07b: libr3's int8 MoE rows against libr4d's unit unchanged, Flash-Next tp2 (2026-12-07)

Question: can libr3d-bc serve `moe_gemm_w4a8i8` (dtype `w4nl64a8i8h`, the row Flash-Next's routed experts use) from libr4d's `r4d_moe.hip` unchanged,
in place of libr3's rewritten copy? Card-free first: the two units are not asm-identical on gfx1100. Of 185 kernels each, 69 are identical and 116
differ: all 114 `moe_gemm_q_kernel` instantiations (58 with the int8 flag) and 2 `moe_down_dec_kernel`. Cause: block 7 of libr3's
`native/r4d_moe.hip.rw` sizes the activation tile `FM * r3_fp8_f16_pitch` (room for halves) for every instantiation, so every shared-memory offset and
the register allocation move (largest group segment 55,808 bytes in libr3, 46,080 in the verbatim unit).

Served A/B, Flash-Next hcbf16, tp 2 on the two 7900 XTX, `radiance --config` run directly (host-pool-mib 45056; experts partly streamed from host,
so decode is host-paced), kernels `libbciqr,libr3d-bc,libr3,libr3moe,libref`. A: libr3d-bc from main (libr3 serves the row). B: libr3d-bc with the
verbatim unit (`moe_gemm_w4a8i8_bc`). Order A B B A, one server start each. `debug-graph` prints show the rows: A `moe_gemm_w4a8i8 (libr3)` x12, B
`moe_gemm_w4a8i8_bc (libr3d-bc)` x12 (`moe_gemm_bf16` from libr3 in both).

## Output and request timing (8 prompts x 96 tokens, three ~3,000-token prompts)

Text sha256 over the eight prompts identical in all four runs, KL 0, drafter 565 / 918 in every run.

| | A1 | A2 | B1 | B2 |
|---|---|---|---|---|
| short prompts, mean decode tok/s | 63.76 | 63.74 | 63.40 | 63.44 |
| sum of the 11 request totals, s | 28.45 | 28.40 | 28.54 | 28.53 |
| long prompts, ttft s | 3.57 3.68 3.34 | 3.55 3.68 3.33 | 3.55 3.69 3.33 | 3.55 3.69 3.33 |

B is 0.5 percent slower in decode on seven of eight short prompts and equal on the long ones; the replicates agree within 0.05 percent.

## Kernel time: `profile-ops` on the same graph (rank 0, last table of the run; every call of every layer, A B B A)

Not comparable with an unprofiled run (the option restores synchronisations), but both arms carry the same distortion and issue the same calls.

| op | calls | A1 us/call | B1 | B2 | A2 |
|---|---|---|---|---|---|
| moe_gemm_q token operand, N 512 (odd part), gate_up | 16,311 | 628.9 | 644.0 | 646.8 | 627.5 |
| moe_gemm_q token operand, N 768, gate_up | 16,311 | 408.5 | 418.4 | 415.5 | 409.4 |
| moe_gemm_q sorted operand, N 2560, down | 32,622 | 278.0 | 275.2 | 275.8 | 278.4 |
| moe_gemm (bf16) rows, same in both arms | 2,560 | 23.7 / 10.2 | 23.8 / 10.3 | 23.8 / 10.3 | 23.8 / 10.3 |

The verbatim unit is 2.3 to 2.5 percent slower on the two gate_up projections (outside the 0.2 to 0.4 percent spread between replicates) and about 1
percent faster on down; weighted by calls, the MoE GEMM time is 1.2 percent higher in B. That accounts for the small decode gap above.

Verdict (lead's rule: any shape clearly slower, libr3 keeps the row until S14): libr3's larger activation tile in shared memory is not a pure cost on
the int8 route; it is faster on gate_up. The unit is not moved in this programme step; the same A/B is the cutover check (S13).
