# GLM05: h128 GQA 8 attention rows in libr3d-bc

Status: row tables, tests and resource records done; card proofs pending.

Done (no card): the eight rows match libr4d's descriptors field by field after macro expansion
(`tools/tests/release/test_attn_h128_gqa8_in_libr3d_bc.py`, fixture `libr4d_attn_h128_gqa8_rows.json` from the pinned v2.11.0 source), with the
two deliberate differences of the query-row rows stated in the test; the new rows are in `EXPECTED_ROWS` and the table lists.

Resource records (no card; `bc_plugin_ab.py build` against the lane build of the 2.11.0 bump, plugin built from this branch, 787 s, 4,407 kernel
records unchanged, none removed, 70 symbols and 34 more instantiations added): the head_dim 128 gqa-8 kernels the new rows launch have no spills,
VGPR 168 to 228 (decode), 192 to 199 (prefill), LDS 6,144 to 7,024 (decode) and 27,392 (prefill), no scratch. The unit
`r4d_attn_paged_gqa8.hip` is built as upstream builds it, so it also carries a head_dim 256 leg that no row here registers: those kernels
(VGPR 240 to 256, spills 15 to 83, a dead part of the module) are not reachable; turning the leg off needs a define the unit does not take unchanged.
The old libr3 build of the same kernels was not rebuilt; the comparison is against what the unit compiles to today, and the new rows have no spill.

Pending, in this order, each recorded here under `<work-root>` paths when run:

1. Resource records: done above (the assembly compare against the old libr3 build, `unit_asm_compare.py`, is optional).
2. Output hashes on one gfx1100 card (`own_rows_output_compare.py`, rad-kbench against libref): `q_len` 1, 8, 9, 16; context 512, 2048, 8192;
   window 0 and 2048; prefill M 256 and 2048 with and without the window. Identity: the window row at window > context equals the global row.
3. Timing at `q_len` 9 to 16: the query-row body against the prefill row (decides whether a wider tile is worth a row of its own).
