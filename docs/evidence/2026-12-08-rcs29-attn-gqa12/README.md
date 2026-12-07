# RCS29 S08e (part 1): Flash-Next's gqa-12 E4M3 attention rows from libr3d-bc

Three rows move from libr3 to libr3d-bc: `attn_prefill_h256_gqa12_fp8kv`, `attn_decode_h256_gqa12_fp8kv`, `attn_decode_gq_h256_gqa12_fp8kv` (the rows Flash-Next's
page-4 E4M3 cache selects). They serve libr4d's unit `r4d_attn_paged_h256_gqa12` through the same shim headers as the gqa-8 unit (`units/attn12.hip`), with no
rewrite block (libr3 carries none for it). The other gqa-12 rows of libr3 (b16, i8, i4r, i6r, V4 caches, and every rotated gated form) are selected by no shipped
config and stay in libr3 for the S13 audit (`docs/design/radiance-libr3-row-disposition.md`).

Reach (grep of engines/radiance/configs at this commit, `server.kernels`): the only shipped config that lists libr3d-bc is `qwen4-tp2-xtx-iq4r` (`libbciqr,libr3d-bc,libr3,libr3moe,libref`),
and Qwen4 is a gqa-8 model, so it cannot select these gqa-12 rows. Every Flash-Next config lists libr4d or libr3 without libr3d-bc (`flashnext-2xtx*`, `flashnext-4gpu*`,
`flashnext-r9700`: `libr4d`; `flashnext-tp2xtx`, `flashnext-tp2xtx-r9700`: `libr3`). So no shipped config both lists libr3d-bc and reaches these rows: they are not live anywhere today.
They go live for a Flash-Next config when that config gains libr3d-bc (the RCS29 S13 rehearsal/cutover); S13 must serve each such config with the rows and compare.

Evidence (card-free, pin source slice b28e32b5):
- Row table: field for field against libr4d after macro expansion (`test_attn_gqa12_in_libr3d_bc`, fixture `libr4d_attn_gqa12_rows.json`), with mutation checks.
- Reference registry: the built libr3d-bc rows answer priority, concurrent (1), chain (2 for the plain decode row only) and collective (0) exactly as the libr3 rows they
  replace (`test_attn_prefill_built_so` against a built libr3.so of the same pin; `test_libr3d_bc_reference_rows` EXPECTED_ROWS now 77). This runs in the lane.
- Device code (lab-qualified at this pin, NOT a recurring CI check): `units/attn12.hip` compiled for gfx1100 gives the same device assembly as libr3's build of the same unit
  (758,842 lines after normalising the per-translation-unit `__hip_cuid_*` symbol). Host launcher code differed only in that symbol and in section placement of two statics (one-off
  manual compare). A pin change that touches the unit, the shim headers or the compiler needs the compare re-run:
  `python3 tools/lab/radiance/unit_asm_compare.py --baseline-build <libr3 ninja dir> --baseline-source r4d_attn_paged_h256_gqa12 --new-build <libr3d-bc ninja dir> --new-source attn12 --out <dir>`
  (both builds configured from the same radiance source; it reads each build's compile command with `ninja -t commands`).
- Helper fix found on the way: libr4d's chain list builds `attn_decode_h256_gqa12_fp8kv` from adjacent string literals; the fixture reader had read them as separate
  names, so the chain answer for macro-built names was never checked. `libr4d_rows.parse_bc_chain` now requires each entry to be exactly adjacent string literals (anything else
  fails closed) and an absent `kBcChained` is an error when the patched source is present (`test_libr4d_rows_chain_names`, with mutations).
- The ownership tests of the owned row tables (`bc_*_owns`) now compare pointers for equality in a loop, not with relational operators across the array bounds.

Not measured here: a served run (none is possible today, see Reach).
