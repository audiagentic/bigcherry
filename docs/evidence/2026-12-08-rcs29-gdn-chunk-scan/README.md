# RCS29: gdn_chunk_scan_k128_v128_c64_bf16 into libr3d-bc, bit-exact against libr3

The row is libr4d's `r4d_gdn_chunk_scan_k128_v128_c64_bf16` unit built unchanged through the shim headers (units/s09_gdn_scan.hip). Through those headers the unit assembles to different
text than libr3's build of it (72,773 against 73,289 lines: scheduling and register allocation, the WMMA bodies are the same), so the move was gated on an output compare.

## Compare

`chunk_scan_compare.cpp` (this directory) loads two libraries, libr3 and the unit compiled through `bc_gfx11_compat.h`, and calls each one's exported raw entry
`r4d_gdn_chunk_scan_k128_v128_c64_bf16` on the same random inputs, then compares the output `o` and the final state `ht` byte for byte. It refuses a vacuous result
(an output that is mostly unwritten or all zero).

- Head counts: (Hg, H) = (8, 16) Qwen4 on two ranks, (16, 16), (16, 32) Qwen4 unsplit, (16, 48) the 27B unsplit, (8, 24) the 27B on two ranks. The unsplit counts are
  `linear_num_key_heads` / `linear_num_value_heads` of the model configs; K = V = 128, chunk 64, scale 0.0883883.
- State f32 and f16, with and without an initial state; sequence layouts {2048}, {64}, {100}, {1}, {1000,1048}, {17,2031}, {513,511,1024}.
- Result: 140 of 140 cases bit-exact, maximum deviation 0. One card (a 7900 XTX), gpu0 lease, two runs.

The raw entry is what the row wrapper `r4d_rad_gdn_chunk_scan` calls after its shape checks, which are shared source. A served ABBA is therefore not needed.

`r4d_gdn_dims`, which the kkt-solve and recurrent-update units call, is now defined by this unit; the stub S09 carried in r4d_cfg.cpp is removed.
