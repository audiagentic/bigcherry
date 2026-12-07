# RCS29 S08e (part 2): the vision tower's attention row and the int8 activation quantiser rows from libr3d-bc

Four rows move from libr3 to libr3d-bc: `attn_vit_h72_bf16` (unit `r4d_attn_vit_h72_bf16`, built in `units/vit.hip`) and `quant_act_i8g`, `had_quant_act_i8g`, `had_quant_act_iq8r`
(unit `r4d_quant_act_fp8`, built in `units/quant_act.hip`). Both units are libr4d's text through the shim, no rewrite block (libr3 carries none for them). Priority is libr4d's
R4D_PRIO_ONLY; none has a scratch hook, tunable, layout hook or operand shape. The other rows of the quant unit (`quant_act_fp8`, `quant_act_fp8_g32`, the fp8 rotated form) and of the vision
family are in other disposition states (docs/design/radiance-libr3-row-disposition.md).

Reach (graph-selection survey, fact for the shipped Qwen4 config: `attn_vit_h72_bf16` and `had_quant_act_i8g` are selected on Qwen4; `quant_act_i8g` and `had_quant_act_iq8r` are not): `attn_vit_h72_bf16` is selected by the 27B, Flash-Next and Qwen4 vision graphs; `had_quant_act_i8g` by 27B and Qwen4; `quant_act_i8g` by Flash-Next; `had_quant_act_iq8r` by 27B.
The only shipped config listing libr3d-bc is `qwen4-tp2-xtx-iq4r`, which lists it AHEAD of libr3, so on Qwen4 this PR changes the served code of two rows today: `attn_vit_h72_bf16` (vision tower) and `had_quant_act_i8g`.
The other two rows are live in no shipped config until one gains libr3d-bc (S13).

Evidence (card-free, pin source slice b28e32b5):
- Row table field for field against libr4d after macro expansion (`test_quant_vit_rows_in_libr3d_bc`, fixture `libr4d_quant_vit_rows.json`, with mutation checks); built plugin answers priority,
  concurrent (1), chain (2 for `quant_act_i8g` and `had_quant_act_iq8r`, which libr4d's chain list names), collective (0) like the libr3 rows (lane; EXPECTED_ROWS 81).
- Device code, lab-qualified at this pin (not a CI check; `tools/lab/radiance/unit_asm_compare.py`, command in the part 1 evidence): `vit.hip` gives the same device assembly as libr3's build
  of `r4d_attn_vit_h72_bf16` (5,126 lines), `quant_act.hip` the same as `r4d_quant_act_fp8` (23,911 lines), after normalising the `__hip_cuid_*` symbol.

Not measured here: a served run on Qwen4. A swapped kernels home is refused by an installed release (the verified-home check), so a served ABBA needs a candidate release built from this branch; the control (2060.0.4, Qwen4, 8-prompt text hash d210e446a8a25c0a, image answered) is recorded. The argument that the rows cannot differ is: the same unit text, identical device assembly, equal launch/priority/concurrent/chain answers, and the same priority as libr3's rows.
