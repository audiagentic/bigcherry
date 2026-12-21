# GLM02: h128 GQA 16 attention rows in libr3d-bc

Status: row tables, tests, plugin build, bf16 card results and the first TP2 runs done. Open: a KLD against a reference.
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

Plugin build (`bc_plugin_ab.py build` against the 2.11.0 lane build, no lease): 4,407 kernel records unchanged, none removed, 248 symbols added.

Card results (gfx1100 card 0, 2026-12-21, rad-kbench with the plugin built from this branch; `--record-rows` into the new rows' constraints, then `--all-rows`):

- bf16 replay: 58 cases checked, 58 passed, worst rel_l2 1.56e-3; the 7 cases that failed are libr3d's own rows refusing a geometry; none of the six new rows failed.
- Timing (median, q_len 1, gqa 16): decode 9.1 us, any-window row 12.8 to 13.5 us, prefill 17.8 us.
- i8 replay: not possible (kbench cannot describe the operands of an i8 attention case); the i8 proof is the end-to-end TP2 run.

End-to-end runs (Muse Glimmer 1.5 30B IQ8R, two gfx1100 cards, TP2, i8 KV, the plugin built from this branch, 2026-12-21): the three i8 rows (decode, prefill, window)
are selected and no attention or GEMM op resolves to libref. 262,144 context, 4 sequences, no speculation: 47.4 tok/s single stream (21.1 ms a step), 4 concurrent
streams identical to their single-stream texts, a 260,116-token prompt returns the passcode placed at its start. With DFlash2 drafts (3, 7, 15) some greedy texts
differ from the no-speculation ones at a few fixed positions (see the margins below).

Logprob margins at the differing tokens (2026-12-21, same build; four stream prompts, 128 tokens, 5 alternatives a token; draft widths 0, 3, 7, 15, single stream twice
and one concurrent round, each against the no-speculation single stream): every first differing token has a top-two margin of 0.002 to 0.083 nats on both paths, while
the chosen token's logprob over the identical prefix already differs between paths by up to 0.02 to 0.11 nats, including concurrent against single without speculation
(where no text changed). So the differences are near ties decided by numeric differences between execution paths. Whether differences of that size are expected for this
i8 build is not established; that needs the KLD against a bf16 reference.


Card proof for the merge, agreed with the lead: the window A bf16 replay and the TP2 runs above.
