# RCS29: the stacked S09 + S10 + S11 candidate, Qwen4 ABBA

Candidate: ONE lane build (`radiance:stock:linux-radiance`) of a throwaway branch stacking the three open row moves, S09 (11 dense GEMM / gdn / qsa / prefetch rows), S10 (7 fused quantiser rows) and S11 (4 bf16
routed-experts rows), on main at the 2060.0.8 release. Control: installed bc-radiance 2060.0.8. Config: the shipped `qwen4-tp2-xtx-iq4r` (the only shipped config listing libr3d-bc, ahead of libr3), cards 0 and 1,
one `agent-lease` per arm, order control, candidate, candidate, control, a fresh engine start per arm, temperature 0. Each arm: image probe, the four text prompts (96 max tokens), image probe, the four text prompts.

## Result

| | control (2 arms) | candidate (2 arms) |
|---|---|---|
| text hash over the four prompts | d210e446a8a25c0a, every round | d210e446a8a25c0a, every round |
| image probe (448 x 448) | answered "red circle green square", 0.18 to 0.20 s | answered, same text, 0.18 to 0.19 s |
| per-prompt decode seconds (mean of 4 rounds) | 0.389 / 0.130 / 0.068 / 0.475 | 0.387 / 0.132 / 0.068 / 0.475 |
| activation line, op bands per plugin | libbciqr 80, libr3 1514, libr3_generic 493, libr3d-bc 631, libref 2016 | libbciqr 80, libr3 559, libr3_generic 493, libr3d-bc 1585, libref 2015 |

The decode time is unchanged because the moved rows run the same kernels (device assembly identical, per-symbol for the moe unit; see each slice's evidence).

## Selected row per op band (`selection-*.txt`, from each arm's /graph export; `selection-diff.txt`)

165 bands in the candidate against 166 in the control. For every band both arms have, the selected kernel (name without the `_bc` suffix), its priority and the op count are equal; the only change is the plugin, libr3 to libr3d-bc,
for exactly these rows (bands): gate_had_quant_i8g (1), gated_had_quant_i8g (3), gdn_conv_recurrent_update_had (1), gdn_kkt_solve (1), gdn_recurrent_update (1), gemm_bf16_nt_m16 (6), gemm_bf16_nt_m64 (6),
gemm_bf16_nt_tiled (2), gemm_bf16_nt_bias_tiled (7, the vision tower's bias GEMM), moe_gather (1), moe_scatter (1), prefetch (4), qsa_score (1), router_gemm_topk_scatter (1). Total 36 bands (the 955 libr3 to
libr3d-bc change in the activation line counts every op instance).

Not selected on this config, so no band exists to compare: gate_quant_fp8, gated_quant_fp8 and the iq8r forms of the S10 rows, moe_gemm_bf16 (its experts are IQR), gdn_chunk_scan (stays in libr3).

The one band difference: the DFlash2 draft head (gemm_nt_q, w2a8, N 124160, M 1 to 12). The control shows two bands, `M <= 8` and `M in (8, 12]`, both selecting libr3's gemm_w2a8_nt (priority 50); the candidate shows
one band `M <= 12` selecting libr3d-bc's gemm_w2a8_nt (priority 50). The split in the control comes from the 39 higher-listed libr3 rows the plan has to rule out before reaching libr3's row (several carry an M boundary at 8);
the candidate's row is reached after 13, and the boundary no longer cuts the range. Same row, same tunables (wv 1, sk 0, mb 0, npw 1, nt 1) at every M of the range. The 2016 to 2015 libref count is the same band.

## Overlap audit (moved rows against libr3_generic / libr3d bands)

In every band whose plugin changed, the control's selected row was libr3's (never libr3_generic, libbciqr or an existing libr3d-bc row), and the candidate's row has libr3's priority (equal numbers: the moved rows carry
libr4d's R4D_PRIO_ONLY values the all-rows compare pins against libr3.so). libr3_generic keeps 493 bands and libbciqr 80, unchanged; no band went to a different plugin than libr3d-bc. So no moved row displaces another plugin's
band when libr3d-bc is listed first. GDN rows `concurrent 1` was confirmed consistent with upstream (libr4d's rows answer 1).

Events of every arm: `events/*.json` (start, image, text with per-prompt hash, tokens and seconds, stop). The graphs themselves (10 MB each) are not stored; the selection files are their per-band summary.
