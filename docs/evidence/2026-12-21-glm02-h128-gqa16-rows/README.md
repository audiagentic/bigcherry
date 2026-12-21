# GLM02: h128 GQA 16 attention rows in libr3d-bc

Status: row tables, tests and the full plugin build done (no card). bf16 replay and timing on a card, and the i8 proof in the TP2 run, are pending.
XTX pair, then GLM07's KLD): rad-kbench cannot describe the operands of an i8 attention case.

Muse Glimmer 1.5 at two ranks has one kv head and its 16 query heads on each card (local gqa 16); GLM05 covered the three-rank layout (gqa 8). libr4d serves gqa 16
at head_dim 128 from two units, neither of which libr3d-bc compiled before:

- `r4d_attn_paged_h128_gqa16.hip`: global prefill and decode (decode `q_len` up to 8; it builds with the head_dim 256 leg off).
- `r4d_attn_paged_window.hip`: the any-window row (sliding layers, any `q_len`; also the global layers' verify of 9 to 16 positions). The unit has a WMMA prefill
  path; the shim already maps the gfx12 WMMA builtins, and a device-only compile for gfx1100 (no card) emitted `v_wmma_f32_16x16x16_bf16` with no error and no spill, so no rewrite
  was needed.

Resource records from that compile (head_dim 128 kernels, gfx1100, no card): window scalar decode/merge VGPR 112 to 141 (gqa 16: 120 to 135), LDS 16,424 bytes;
window WMMA prefill VGPR 210 to 218, LDS 27,016, no scratch, no spill; global gqa 16 prefill VGPR 192 to 199, LDS 27,392; decode VGPR 168 to 228, LDS 7,024; no spill, no scratch.

Plugin build (`bc_plugin_ab.py build` against the 2.11.0 lane build, no lease): 4,407 kernel records unchanged, none removed, 248 symbols added; the head_dim 128 gqa 16 kernels have no spills.

Done (no card): the six rows match libr4d's descriptors field by field after macro expansion
(`tools/tests/release/test_attn_h128_gqa16_in_libr3d_bc.py`, fixture `libr4d_attn_h128_gqa16_rows.json` from the pinned v2.11.0 source); the new rows are in
`EXPECTED_ROWS` and the table lists.

Pending: bf16 replay and timing on one gfx1100 card (short `gpu` lease), then the i8 proof in GLM02's TP2 run.
