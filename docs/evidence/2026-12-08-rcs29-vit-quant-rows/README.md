# RCS29 S08e (part 2): the vision tower's attention row and the int8 activation quantiser rows from libr3d-bc

Four rows move from libr3 to libr3d-bc: `attn_vit_h72_bf16` (unit `r4d_attn_vit_h72_bf16`, built in `units/vit.hip`) and `quant_act_i8g`, `had_quant_act_i8g`, `had_quant_act_iq8r`
(unit `r4d_quant_act_fp8`, built in `units/quant_act.hip`). Both units are libr4d's text through the shim, no rewrite block (libr3 carries none for them). Priority is libr4d's
R4D_PRIO_ONLY; none has a scratch hook, tunable, layout hook or operand shape. The other rows of the quant unit (`quant_act_fp8`, `quant_act_fp8_g32`, the fp8 rotated form) and of the vision
family are in other disposition states (docs/design/radiance-libr3-row-disposition.md).

Reach: the only shipped config listing libr3d-bc is `qwen4-tp2-xtx-iq4r` (see the part 1 evidence); these rows are live there only if libr3d-bc is asked first and the config selects them (its
vision tower and its IQ8R/int8 activation path). Every other config reaches libr3 first.

Evidence (card-free, pin source slice b28e32b5):
- Row table field for field against libr4d after macro expansion (`test_quant_vit_rows_in_libr3d_bc`, fixture `libr4d_quant_vit_rows.json`, with mutation checks); built plugin answers priority,
  concurrent (1), chain (2 for `quant_act_i8g` and `had_quant_act_iq8r`, which libr4d's chain list names), collective (0) like the libr3 rows (lane; EXPECTED_ROWS 81).
- Device code, lab-qualified at this pin (not a CI check; `tools/lab/radiance/unit_asm_compare.py`, command in the part 1 evidence): `vit.hip` gives the same device assembly as libr3's build
  of `r4d_attn_vit_h72_bf16` (5,126 lines), `quant_act.hip` the same as `r4d_quant_act_fp8` (23,911 lines), after normalising the `__hip_cuid_*` symbol.

Not measured here: a served run (the vision probe on a libr3d-bc-first Qwen4 config is the S13 rehearsal's job).
