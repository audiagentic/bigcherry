# RCS29: which weight encodings each shipped serving config reaches (2026-12-07)

`tools/lab/radiance/config_reach.py` runs `rad-info -v` (host only, GPU visibility cleared, no card) over every model container named by
`engines/radiance/configs/*.yaml` and lists the architecture, the weight encodings, tp, KV dtype, speculation and kernel list per config.
It is format-level evidence, not a per-op graph: `radiance --debug-graph` needs a device and rad-kbench's host backend refuses two-plane
containers (the DFlash and IQR ones), so neither gives a per-config graph card-free. What the table does settle is whether a kernel family
can be asked for at all.

Pin 2.6.0 tools (the `rad-info` of the 2.5.0-bump build, whose container reader is the same), 25 configs, 7 distinct containers.

| config | model | architecture | tp | kv | spec | kernels | weight encodings | families |
|---|---|---|---|---|---|---|---|---|
| flashnext-2xtx-combine.yaml | flashnext | qwen4exp | 1 | fp8 | 3 | libbciqr,libr4d,libr3moe,libref | bf16, control, fp8_e4m3*bf16, fp8_e4m3*f32, i64, i8*bf16, u2*f16-u8, user | - |
| flashnext-2xtx-rdna2-head.yaml | flashnext | qwen4exp | 1 | fp8 | 3 | libbciqr,libr4d,libr3moe,libref | bf16, control, fp8_e4m3*bf16, fp8_e4m3*f32, i64, i8*bf16, u2*f16-u8, user | - |
| flashnext-2xtx-rdna2-tail-combine.yaml | flashnext | qwen4exp | 1 | fp8 | 3 | libbciqr,libr4d,libr3moe,libref | bf16, control, fp8_e4m3*bf16, fp8_e4m3*f32, i64, i8*bf16, u2*f16-u8, user | - |
| flashnext-2xtx-rdna2-tail.yaml | flashnext | qwen4exp | 1 | fp8 | 3 | libbciqr,libr4d,libr3moe,libref | bf16, control, fp8_e4m3*bf16, fp8_e4m3*f32, i64, i8*bf16, u2*f16-u8, user | - |
| flashnext-2xtx.yaml | flashnext | qwen4exp | 1 | fp8 | 3 | libbciqr,libr4d,libr3moe,libref | bf16, control, fp8_e4m3*bf16, fp8_e4m3*f32, i64, i8*bf16, u2*f16-u8, user | - |
| flashnext-4gpu-bf16i8.yaml | flashnext | qwen4exp | 1 | bf16_i8 | 3 | libbciqr,libr4d,libr3moe,libref | bf16, control, fp8_e4m3*bf16, fp8_e4m3*f32, i64, i8*bf16, u2*f16-u8, user | - |
| flashnext-4gpu.yaml | flashnext | qwen4exp | 1 | fp8 | 3 | libbciqr,libr4d,libr3moe,libref | bf16, control, fp8_e4m3*bf16, fp8_e4m3*f32, i64, i8*bf16, u2*f16-u8, user | - |
| flashnext-r9700.yaml | flashnext | qwen4exp | 1 | fp8 | 3 | libbciqr,libr4d,libref | bf16, control, fp8_e4m3*bf16, fp8_e4m3*f32, i64, i8*bf16, u2*f16-u8, user | - |
| flashnext-tp2xtx-r9700.yaml | flashnext | qwen4exp | 2 | fp8 | 3 | libbciqr,libr3,libr3moe,libref | bf16, control, fp8_e4m3*bf16, fp8_e4m3*f32, i64, i8*bf16, u2*f16-u8, user | - |
| flashnext-tp2xtx.yaml | flashnext | qwen4exp | 2 | fp8 | 3 | libbciqr,libr3,libr3moe,libref | bf16, control, fp8_e4m3*bf16, fp8_e4m3*f32, i64, i8*bf16, u2*f16-u8, user | - |
| qwen27b-2xtx.yaml | qwen27b | qwen35 | 2 | bf16_i8 | 3 | libbciqr,libr3,libref | bf16, control, i8*bf16, u2*f16-u8, user | - |
| qwen27b-tp3-long-q4bc.yaml | qwen27b | qwen35 | 3 | bf16_i8 | 3 | libbciqr,libr3,libr4d,libref | bf16, control, fp4_e2m1*e8m0, i32, u2*f16-u8, u6*bf16-u6, user | mxfp4 |
| qwen27b-tp3-long-q6.yaml | qwen27b | qwen35 | 3 | bf16_i8 | 3 | libbciqr,libr3,libr4d,libref | bf16, control, fp4_e2m1*e8m0, i8*bf16, i8*bf16/fwht128, u2*f16-u8, u6*bf16-u6, user | mxfp4 |
| qwen27b-tp3-long-q6bc-fp8.yaml | qwen27b | qwen35 | 3 | fp8 | 3 | libbciqr,libr3,libr4d,libref | bf16, control, i32, u2*f16-u8, u6*bf16-u6, user | - |
| qwen27b-tp3-long-q6bc.yaml | qwen27b | qwen35 | 3 | bf16_i8 | 3 | libbciqr,libr3,libr4d,libref | bf16, control, i32, u2*f16-u8, u6*bf16-u6, user | - |
| qwen27b-tp3-long-q8-bf16.yaml | qwen27b | qwen35 | 3 | bf16 | 3 | libbciqr,libr3,libr4d,libref | bf16, control, i8*bf16, u2*f16-u8, user | - |
| qwen27b-tp3-long-q8-fp8.yaml | qwen27b | qwen35 | 3 | fp8 | 3 | libbciqr,libr3,libr4d,libref | bf16, control, i8*bf16, u2*f16-u8, user | - |
| qwen27b-tp3-long-q8.yaml | qwen27b | qwen35 | 3 | bf16_i8 | 3 | libbciqr,libr3,libr4d,libref | bf16, control, i8*bf16, u2*f16-u8, user | - |
| qwen27b-tp3-q6bc.yaml | qwen27b | qwen35 | 3 | bf16_i8 | 3 | libbciqr,libr3,libr4d,libref | bf16, control, i32, u2*f16-u8, u6*bf16-u6, user | - |
| qwen27b-tp3-q8-capacity.yaml | qwen27b | qwen35 | 3 | bf16_i8 | 3 | libbciqr,libr3,libr4d,libref | bf16, control, i8*bf16, u2*f16-u8, user | - |
| qwen27b-tp3-q8.yaml | qwen27b | qwen35 | 3 | bf16_i8 | 3 | libbciqr,libr3,libr4d,libref | bf16, control, i8*bf16, u2*f16-u8, user | - |
| qwen4-r9700-iq4r-ram.yaml | qwen4 | qwen4exp | 1 | i8 | 3 | libbciqr,libr4d,libref | bf16, control, fp8_e4m3*bf16, fp8_e4m3*f32, i64, i8*bf16, i8*bf16/fwht128, u2*f16-u8, user | - |
| qwen4-r9700-iq4r.yaml | qwen4 | qwen4exp | 1 | i8 | 3 | libbciqr,libr4d,libref | bf16, control, fp8_e4m3*bf16, fp8_e4m3*f32, i64, i8*bf16, i8*bf16/fwht128, u2*f16-u8, user | - |
| qwen4-tp2-xtx-iq4r.yaml | qwen4 | qwen4exp | 2 | i8 | 3 | libbciqr,libr3d-bc,libr3,libr3moe,libref | bf16, control, fp8_e4m3*bf16, fp8_e4m3*f32, i64, i8*bf16, i8*bf16/fwht128, u2*f16-u8, user | - |

## What it settles

- **MXFP4 is reached.** The `qwen27b-tp3-long-q6` and `qwen27b-tp3-long-q4bc` containers carry an MXFP4 DFlash drafter
  (`fp4_e2m1*e8m0`, group 32: `dflash.fc` and the drafter's attention and FFN weights). The drafter's dense GEMMs at speculation 3 are the
  `gemm_nt_q` `mxfp4a8` rows: M of 1 to 16 at decode, the rows `r4d_gemm_mxfp4a8_{decode,gemv,tiled}` and the RAD47 rule serve. Where the
  drafter runs in a three-rank world decides whether libr3 (gfx1100) or libr4d (gfx1201) serves it; that is a placement fact only an engine
  run shows. The survey's earlier "(c), no config names an MXFP4 container" was wrong and is withdrawn: the MXFP4 trio, the RAD47 rule and its
  three `rewrites.txt` rules stay until a placement check shows the drafter never runs on a gfx1100 rank.
- **DS41 is not reached**: no container in any config has the DeepSeek architecture or encodings. The DS41 prefetch rewrite is still
  deletable in principle, but `r4d_ds41_ggml.hip` is included by `r4d_ds41_ggml_mr.hip`, shares `r4d_ggml_wmma` and has a unit-sharing entry,
  so removing it means excluding at least two units and needs a libr3 compile to prove, not a source reading. Held.
- **Shelved rewrites** are unreferenced by any config (separate PR).
