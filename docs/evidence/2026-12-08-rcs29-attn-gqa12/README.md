# RCS29 S08e (part 1): Flash-Next's gqa-12 E4M3 attention rows from libr3d-bc

Three rows move from libr3 to libr3d-bc: `attn_prefill_h256_gqa12_fp8kv`, `attn_decode_h256_gqa12_fp8kv`, `attn_decode_gq_h256_gqa12_fp8kv` (the rows Flash-Next's
page-4 E4M3 cache selects). They serve libr4d's unit `r4d_attn_paged_h256_gqa12` through the same shim headers as the gqa-8 unit (`units/attn12.hip`), with no
rewrite block (libr3 carries none for it). The other gqa-12 rows of libr3 (b16, i8, i4r, i6r, V4 caches, and every rotated gated form) are selected by no shipped
config and stay in libr3 for the S13 audit (`docs/design/radiance-libr3-row-disposition.md`).

Evidence (card-free, pin source slice b28e32b5):
- Row table: field for field against libr4d after macro expansion (`test_attn_gqa12_in_libr3d_bc`, fixture `libr4d_attn_gqa12_rows.json`), with mutation checks.
- Reference registry: the built libr3d-bc rows answer priority, concurrent (1), chain (2 for the plain decode row only) and collective (0) exactly as the libr3 rows they
  replace (`test_attn_prefill_built_so` against a built libr3.so of the same pin; `test_libr3d_bc_reference_rows` EXPECTED_ROWS now 77).
- Device code: `units/attn12.hip` compiled for gfx1100 with the flags of libr3's build of the same unit gives the same device assembly, apart from the per-translation-unit
  `__hip_cuid_*` symbol (758,843 lines each). Host launcher code differs only in that symbol and in section placement of two statics.
- Helper fix found on the way: libr4d's chain list builds `attn_decode_h256_gqa12_fp8kv` from adjacent string literals; the fixture reader now joins them
  (it had read them as separate names, so the chain answer for macro-built names was not checked).

Not measured here: a served run (the rows are second in the plugin order behind libr3's, so they take effect only where libr3 stops listing them; the S13 rehearsal
covers the served Flash-Next configs).
