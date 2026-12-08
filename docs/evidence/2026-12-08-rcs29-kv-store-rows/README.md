# RCS29 S08e (part 3): the KV-store rows from libr3d-bc

Three rows move from libr3 to libr3d-bc: `kv_store_fp8`, `kv_store_page16_b16i8` (launchers in unit `r4d_model_bf16`, built in `units/model_bf16.hip`) and the fused
`qk_norm_rope_gate_kv_store_page16_b16i8` (unit `r4d_qk_norm_rope_gate`, `units/qk_norm.hip`; fusion hook `r4d_fuse_qk_norm_rope_gate_kv_store`, libr4d's own, built by `fuse.cpp`).
Both units are libr4d's text through the shim headers, no rewrite block (libr3 carries none for them). Priority is libr4d's R4D_PRIO_ONLY; none has a scratch hook, tunable or layout hook.
The other rows of the two units (the b16f8, streamed, fp8v4, k6v4 and i4r stores, the logits GEMMs, the streamed fused form) stay in libr3 (docs/design/radiance-libr3-row-disposition.md). With this
part no row of group S08e is planned any more; the group is gone from the disposition table.

Reach: the only shipped config listing libr3d-bc is `qwen4-tp2-xtx-iq4r` (kv-cache-dtype i8, docs/evidence/2026-12-07-rcs29-config-reach). The rows constrain `kv_dtype` to `fp8_e4m3` or `bf16_i8`, so none
is selected on Qwen4 and no card test applies (owner direction 2026-12-08: no windows for dormant rows; one rehearsal per config at S13).

Evidence (card-free, pin source slice b28e32b5):
- Row table field for field against libr4d after macro expansion (`test_kv_store_rows_in_libr3d_bc`, fixture `libr4d_kv_store_rows.json`, with mutation checks for every field class incl. operand shape and
  fusion hook); the built plugin (lane-equivalent scratch build of this branch) answers priority, concurrent (1), chain (2 for the fused row, which libr4d's chain list names), collective (0) like the libr3 rows,
  and the all-rows compare against libr3.so (`test_moved_rows_answer_like_the_reference_registry`, 66 moved rows) passes; the whole tools/tests/release suite passes with the built plugin and reference (633 tests).
- Device code, lab-qualified at this pin (`tools/lab/radiance/unit_asm_compare.py`, command in the part 1 evidence; the tool now also accepts a compile command led by a compiler launcher): `model_bf16.hip` gives the
  same device assembly as libr3's build of `r4d_model_bf16` (30,602 lines) and `qk_norm.hip` the same as `r4d_qk_norm_rope_gate` (52,648 lines), after normalising the `__hip_cuid_*` symbol.
