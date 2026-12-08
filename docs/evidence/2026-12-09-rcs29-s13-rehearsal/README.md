# RCS29 S13: rehearsal with libr3 removed

Build: radiance lane from `main` with #2466 and #2475 (all merged since). Control: the shipped kernel lists with libr3 present.
Candidate: a kernels directory without `libr3.so`; `libr3` -> `libr3d-bc` in each list; the gfx1100 entry of `archs.yaml`
naming `libr3d-bc.so` (the helpers). Power profile `stock`.

The first candidate (without #2475) could not start any mixed-card layout: see
`../2026-12-08-rcs29-mixed-rank-collectives/`.

## Step 1: engine declare, all 25 shipped configurations
- Every configuration: both arms exit 0, no error line.
- No device band lost its kernel. Five tp3 configurations have 10 unanswered `attn_paged_gate_had_quant` device bands, the same
  set in the control (a fusion probe).
- No band that libr3 served is taken by libr4d or libr3d. The one substitution is `gemm_iq8r_tiled` ->
  `gemm_nt_q_iq8r_halo_tiled_bc` (accepted before). Where the table names a different library for a row of the same name, it is
  the order in which mixed-card ranks asked.
- The four two-card configurations ask 20-22 band bounds only in the control; each falls in a candidate band served by the
  same row or its twin.

## Step 2: served, one configuration per distinct libr3d-bc row set
Order control, candidate, candidate, control, one lease per arm. Per arm: 5 short greedy prompts, an image prompt, 3 long
prefills, 2 x 600-token decodes (all hashed), 8 concurrent streams. Values are means over the arms of a side.

| Configuration | Arms | Texts | Prompt tokens | Long TTFT s, control / candidate | Decode ms per token, control / candidate | 8 streams tok/s, control / candidate |
|---|---|---|---|---|---|---|
| qwen27b-tp3-q8 | 4 | identical | 6184 | 2.38 / 2.31 | 8.26 / 8.26 | 704 / 704 |
| qwen27b-tp3-q6bc | 4 | identical | 6184 | 2.48 / 2.45 | 8.72 / 8.73 | 663 / 663 |
| qwen27b-tp3-long-q4bc | 4 | identical | 30057 | 12.53 / 12.59 | 8.44 / 8.45 | 620 / 620 |
| qwen27b-tp3-long-q6 | 6 | identical | 30057 | 12.01 / 12.20 | 9.13 / 9.11 | 649 / 658 |
| qwen27b-tp3-long-q6bc-fp8 | 4 | identical | 30057 | 11.95 / 11.86 | 8.91 / 8.90 | 646 / 645 |
| qwen27b-tp3-long-q8 | 4 | identical | 30057 | 12.55 / 12.61 | 8.29 / 8.28 | 691 / 712 |
| qwen27b-tp3-long-q8-bf16 | 4 | identical | 30057 | 12.53 / 12.58 | 7.72 / 7.71 | 680 / 680 |
| qwen27b-tp3-long-q8-fp8 | 4 | identical | 30057 | 12.47 / 12.43 | 7.98 / 7.97 | 671 / 678 |
| qwen27b-2xtx | 4 | identical | 6184 | 2.36 / 2.16 | 9.87 / 9.83 | 496 / 518 |
| qwen4-tp2-xtx-iq4r | 4 | identical | 30057 | 6.73 / 6.73 | 4.36 / 4.36 | 889 / 908 |
| flashnext-tp2xtx | 4 | identical | 30057 | 18.66 / 18.54 | 10.16 / 10.09 | 305 / 309 |
| flashnext-2xtx | 6 | identical | 30057 | 9.07 / 9.07 | 9.33 / 9.46 | 444 / 444 |

- Two configurations were run with six arms to settle one reading each. `flashnext-2xtx`: one decode in one candidate arm read
  10.30 ms per token, 9.54 and 9.51 on repeat against 9.55-9.56 control; its table value includes the outlier.
  `qwen27b-tp3-long-q6`: one control arm prefilled in 11.6 s, the other control arms in 12.1-12.3 s, the candidate arms in
  11.9-12.4 s.
- `libr3.so` was not mapped by any candidate engine or helper process. The gfx1100 helper selected `moe_gemm_w4a8_bc`,
  `had_quant_act_fp8_bc` and `gated_had_quant_fp8_bc` where the control selected the libr3 rows, with the same form switches.
- Configurations covered by a served one with the same row set: `qwen27b-tp3-long-q6bc` (q6bc), `qwen27b-tp3-q8-capacity`
  (long-q8), `flashnext-tp2xtx-r9700` (tp2xtx), the other gfx1100-helper Flash-Next layouts (flashnext-2xtx). `flashnext-r9700`
  and the `qwen4-r9700` configurations load neither library.

## Not covered
- No KL measurement: output equality is shown by identical greedy text.
- The control is a same-`main` build with libr3, not the released bundle.
- No shipped configuration sets `attn_native`, so only the default was run.
