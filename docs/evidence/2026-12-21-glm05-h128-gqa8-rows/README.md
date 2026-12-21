# GLM05: h128 GQA 8 attention rows in libr3d-bc

Status: row tables, tests, resource records and bf16 card results done. The i8 proof moves to GLM02 (TP2 control on the XTX pair) and GLM07 (KLD against it), end to end, agreed with the lead: rad-kbench cannot describe the operands of an i8 attention case (libr4d's i8 rows carry no operand-shape hook) and its oracle must be a host library, so no i8 replay or hash compare exists for these rows, upstream's included. The rows are libr4d's unchanged i8 kernels with libr4d's descriptors.

Done (no card): the eight rows match libr4d's descriptors field by field after macro expansion
(`tools/tests/release/test_attn_h128_gqa8_in_libr3d_bc.py`, fixture `libr4d_attn_h128_gqa8_rows.json` from the pinned v2.11.0 source), with the
two deliberate differences of the query-row rows stated in the test; the new rows are in `EXPECTED_ROWS` and the table lists.

Resource records (no card; `bc_plugin_ab.py build` against the lane build of the 2.11.0 bump, plugin built from this branch, 787 s, 4,407 kernel
records unchanged, none removed, 70 symbols and 34 more instantiations added): the head_dim 128 gqa-8 kernels the new rows launch have no spills,
VGPR 168 to 228 (decode), 192 to 199 (prefill), LDS 6,144 to 7,024 (decode) and 27,392 (prefill), no scratch. The unit
`r4d_attn_paged_gqa8.hip` is built as upstream builds it, so it also carries a head_dim 256 leg that no row here registers: those kernels
(VGPR 240 to 256, spills 15 to 83, a dead part of the module) are not reachable; turning the leg off needs a define the unit does not take unchanged.
The old libr3 build of the same kernels was not rebuilt; the comparison is against what the unit compiles to today, and the new rows have no spill.

Card results (gfx1100 card 0, 2026-12-21, rad-kbench with the plugin built from this branch; reports under `<dev-root>/tmp/bigcherry/glm05/`):

- bf16 replay, `--all-rows` on the recorded cases moved into the new rows' constraints (`--record-rows`): libr3d-bc 12 cases, 12 pass, worst rel_l2 1.56e-3
  (query-row body at q_len 9); the prefill rows 8.5e-4 and 1.2e-3. The four failed cases of that run are libr3d's own gqa 6 rows.
- Timing, same cases (`--timing-only`, median): query-row body at q_len 9 9.48 us against the prefill row 18.00 us (1.9 times faster); decode at q_len 1 8.92 us;
  prefill at q_len 64 32.8 us. q_len 16 was not in the recorded cases.
- i8 replay: not done. Recording i8 cases from a Glimmer skeleton recorded 0 cases (libref cannot oracle the i8 cache, and libr3d recorded none), so the i8 rows have no kbench
  replay yet; they are libr4d's unchanged i8 kernels and their descriptors equal libr4d's field by field (test_attn_h128_gqa8_in_libr3d_bc).

Pending, in this order, each recorded here under `<work-root>` paths when run:

1. Resource records: done above (the assembly compare against the old libr3 build, `unit_asm_compare.py`, is optional).
2. Output hashes on one gfx1100 card (`own_rows_output_compare.py`, rad-kbench against libref): `q_len` 1, 8, 9, 16; context 512, 2048, 8192;
   window 0 and 2048; prefill M 256 and 2048 with and without the window. Identity: the window row at window > context equals the global row.
3. Timing at `q_len` 9 to 16: the query-row body against the prefill row (decides whether a wider tile is worth a row of its own).
