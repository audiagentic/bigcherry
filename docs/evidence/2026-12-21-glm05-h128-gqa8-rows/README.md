# GLM05: h128 GQA 8 attention rows in libr3d-bc

Status: row tables and tests done, device proof pending.

Done (no card): the eight rows match libr4d's descriptors field by field after macro expansion
(`tools/tests/release/test_attn_h128_gqa8_in_libr3d_bc.py`, fixture `libr4d_attn_h128_gqa8_rows.json` from the pinned v2.11.0 source), with the
two deliberate differences of the query-row rows stated in the test; the new rows are in `EXPECTED_ROWS` and the table lists.

Pending, in this order, each recorded here under `<work-root>` paths when run:

1. Resource records: VGPRs, spilled VGPRs, scratch and LDS of every instantiation from the built `libr3d-bc.so`, against the same units in the
   old libr3 build (restore tag `rcs29-libr3-restore`); `tools/lab/radiance/unit_asm_compare.py` for the unchanged-unit assembly compare.
2. Output hashes on one gfx1100 card (`own_rows_output_compare.py`, rad-kbench against libref): `q_len` 1, 8, 9, 16; context 512, 2048, 8192;
   window 0 and 2048; prefill M 256 and 2048 with and without the window. Identity: the window row at window > context equals the global row.
3. Timing at `q_len` 9 to 16: the query-row body against the prefill row (decides whether a wider tile is worth a row of its own).
