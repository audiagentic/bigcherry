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

## Served check on Qwen4 (ABBA, one session, 2026-12-08 AEDT)

Arms, each under its own gpu0,gpu1 lease, order A B B A, config `qwen4-tp2-xtx-iq4r` (kernels `libbciqr,libr3d-bc,libr3,libr3moe,libref`), text + image + text per arm:
A = a lane build of main's kernels (control: the #2410 branch build, which touches serving only), B = a lane build of this stack (#2406 + this PR). Both non-installed builds on the same bc-serve route.

| arm | 4-prompt text hash (x2) | per-prompt seconds (96 / 37 / 17 / 96 tokens) | image probe | `attn_dense` selection line |
|---|---|---|---|---|
| A1 | d210e446a8a25c0a, d210e446a8a25c0a | 0.397 0.127 0.065 0.475 | answered 'red circle green square', 0.19 s | `attn_vit_h72_bf16` |
| B1 | d210e446a8a25c0a, d210e446a8a25c0a | 0.400 0.130 0.065 0.474 | answered, 0.18 s | `attn_vit_h72_bf16_bc` |
| B2 | d210e446a8a25c0a, d210e446a8a25c0a | 0.403 0.127 0.065 0.476 | answered, 0.18 s | `attn_vit_h72_bf16_bc` |
| A2 | d210e446a8a25c0a, d210e446a8a25c0a | 0.400 0.131 0.068 0.475 | answered, 0.19 s | `attn_vit_h72_bf16` |

The moved vision attention row is served from libr3d-bc in the candidate (the `_bc` row) and from libr3 in the control. Text hashes are identical in all eight rounds and equal the 2060.0.4 control's; decode time per prompt is within the arm-to-arm noise (the 96-token prompts differ by 0.3 to 1.5 percent either way, B1/B2 against A1/A2 average 0.4032 and 0.4000 s on the first prompt); the image answer is the same. `had_quant_act_i8g` is not named in the engine's selection log (the log lists only some rows), so its served use is covered by the identical text hashes, not a log line.
