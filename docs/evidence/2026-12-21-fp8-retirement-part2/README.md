# fp8 retirement — part 2 inventory

What is left after part 1 (PR #3241, 7790b0950) retired the fp8 prefill modes and V4 KV layouts, given that
fp8 KV is out and bf16_i8 (16/8) is the cache format. Desk check only: nothing was deleted and nothing was
timed.

`fp8-part2.md` lists, per file:line, what each fp8 remnant is (kernel row, patch edit, config key, test),
whether any shipped config uses it, and the DELETE/KEEP verdict. It covers the libr3d-bc fp8-named rows, the
rad0049/rad0051 patch dependency surface (rad0051 needs 11 of rad0049's 13 edits; rad0052 adds further
anchors), the tests and fixtures naming the deleted rows, and the contract/config keys (`kv_cache_dtype`
still offers `"fp8"`). It also records that `vendor/radiance` in the tree is the composed ABI44 source, and
which fp8 rows are bare upstream (vendor-owned, not deletable here) — including a rad0052-created
`attn_decode_h128_gqa4_fp8kv` drafter row and the `bf16_fp8` mixed layout, both flagged for the lead's call.
