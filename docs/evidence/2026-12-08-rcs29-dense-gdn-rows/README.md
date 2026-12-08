# RCS29 S09: dense GEMM, gdn, qsa_score and prefetch rows from libr3d-bc

Eleven rows move from libr3 to libr3d-bc: `gemm_bf16_nt_m16`, `gemm_bf16_nt_m64`, `gemm_bf16_nt_tiled`, `gemm_bf16_nt_bias_tiled`, `gemm_w2a8_nt`, `gdn_kkt_solve_k128_c64_bf16`,
`gdn_recurrent_update_k128_v128_bf16_fp32state`, `gdn_conv_recurrent_update_k128_v128_bf16` (fusion hook `r4d_fuse_gdn_conv_recurrent_update`, libr4d's own, built by `fuse.cpp`),
`gdn_conv_recurrent_update_had_k128_v128_bf16`, `qsa_score_bf16` and `prefetch`. Nine libr4d units (`units/s09_*.hip`) are built unchanged through the shim headers, no rewrite (libr3 compiles the same
text with `r3_compat.h` only). Priority, constraints, strings, operand shapes, layout hooks, the three tunable tables (`tGemmSkinny`, `tGemmBf16Tiled`, `tPrefetch`) and the geometry callback
`r4d_tune_valid_gemm` are libr4d's text; two small hooks libr4d defines in files this plugin does not build are restated in `r4d_cfg.cpp`: `r4d_cfg_prefetch_nb` (the tPrefetch default) and `r4d_gdn_dims`
(128 / 128 / 64, defined in the chunk-scan unit).

**Left in libr3: `gdn_chunk_scan_k128_v128_c64_bf16`** (group S09 keeps this one planned). Its unit built through the shim gives different device assembly from libr3's build (72,773 vs 73,288 lines; the
mix of scalar branches, `v_dual_add_f32` and `v_add_f32` differs), so it is not a class A move and needs its own analysis. The other nine units give identical device assembly.

Reach: the only shipped config listing libr3d-bc is `qwen4-tp2-xtx-iq4r`, which lists it ahead of libr3, so the rows of this family that Qwen4's graphs select change served code
(a Qwen4 window is part of the stacked S09 + S10 + S11 ABBA, recorded with that run).

Evidence (card-free, pin source slice b28e32b5):
- Row table field for field against libr4d after macro expansion (`test_dense_gdn_rows_in_libr3d_bc`, fixture `libr4d_dense_gdn_rows.json`, with mutation checks for every field class incl. the layout, relayout, operand
  shape, fusion hook, tunable table and tune_valid callback); the three tunable tables key by key; `r4d_tune_valid_gemm` compared with the pinned source as text (comments and whitespace aside) with mutation checks.
- Built plugin (scratch build of this branch): the whole tools/tests/release suite passes with the plugin and the libr3 reference (636 tests), including the all-rows compare (74 moved rows) and concurrent / chain / collective answers.
- Device code, lab-qualified at this pin (`tools/lab/radiance/unit_asm_compare.py`): identical to libr3's build for `r4d_gemm_bf16_nt_m16` (27 lines), `_m64` (50,047), `_tiled` (22,225), `r4d_vit_bf16` (236,967), `r4d_gemm_w2a8_nt` (211,089),
  `r4d_gdn_kkt_solve_k128_c64_bf16` (28,793), `r4d_gdn_recurrent_update_k128_v128_bf16_fp32state` (1,032,183), `r4d_qsa_score_bf16` (176,297) and `r4d_prefetch` (592), after normalising the `__hip_cuid_*` symbol.
