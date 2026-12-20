# libr3d-bc rows against upstream libr3d (v2.10.1)

Which of our kernel rows upstream already has, and whether the upstream row accepts the same shapes. Desk check only:
no row was deleted and nothing was timed. `logits_gemm_i8_bc` and `moe_gather_bf16_bc` are the first delete candidates;
the gather row is in a three-row chain that needs a card run first.

`fp8-part2.md`: what is left of fp8 retirement. An inventory only, not yet verified.
