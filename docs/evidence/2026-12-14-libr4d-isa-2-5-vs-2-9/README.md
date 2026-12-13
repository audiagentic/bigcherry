# libr4d gfx1201 code, Radiance 2.5 against 2.9 (card-free)

Question: is the Flash-Next prefill gap of 3-5% (cold TTFT, long prefill; 8.x against 2030.8.0) caused by the code
`libr4d` generates for the engine card? Method: extract the gfx1201 code objects of `libr4d.so` from the
`bc-radiance-2050.6.0` lane build (pin 2.5.0) and from the installed `bc-radiance-2090.8.1` release (pin 2.9.0), read
each kernel's resource record (`llvm-readelf --notes`) and disassemble (`llvm-objdump -d --no-show-raw-insn`), and
compare per symbol. No card was used. Scripts and extracted objects stay in the task scratch under
`<dev-root>/tmp/`.

## Result

| Kernel group | 2.5 | 2.9 | Instruction stream | Resources (VGPR, spills, scratch, LDS) |
|---|---|---|---|---|
| `r4d_attn_prefill_kernel` (paged prefill attention) | 103 | 107 | the 103 common ones identical | identical; 4 new instantiations, none spill |
| `gemm_8a8_prefill_kernel` (int8 prefill GEMM, the dense projections of the Flash-Next container) | 6 | 6 | identical | identical |
| `gemm_i8a8_narrow` / `gemm_i8_kpar` (int8, M <= 64) | 144 | 144 | narrow kernels identical | identical |
| `iqr_gemv`, `iqr_m64`, `iqr_m16`, `iqr_prefill` | 3217 | 3254 | all differ | equal except a few spill moves (+2 to +7) |
| `r4dchain_gemm_i8a8_narrow` (chained decode) | 72 | 72 | all differ | equal |
| `r4d_gemm_wa8_tiled`, `gemm_w4a8_prefill` | | | 31 and 13 kernels differ | spills +1 to +8 on some (for example 3 to 9), two variants 3-4 to 0 |
| `gemm_fp8a8`, `moe_gemm_q`, `ar_rmsnorm_quant` | | | many differ | not examined further |

Common to both builds: 6934 kernels; 71 have a changed resource record, 4130 a changed instruction stream (most
of them IQR and chained kernels).

## What it shows

The Flash-Next container stores its dense linears as int8 (group 128) and its experts as `w4nl64` (served by
`libr3`). Its prefill chunk therefore runs `gemm_i8a8_tiled` (`gemm_8a8_prefill_kernel`) and the paged prefill
attention: both generate identical code in 2.5 and 2.9. The kernels that did change belong to IQR forms, 4-bit or
FP8 dense weights, the chained decode path and the MoE rows, none of which is the prefill chunk's dense path. The
gap is not explained by `libr4d` code generation for the prefill dense GEMM or the prefill attention.

## Not covered

- The selected row for every op on the card (the engine logs only the logits GEMM; resolving the rest needs a
  card). The dispatch above is read from the container's recipe and the row table.
- Host-side launch choices (grid and split selection), the `libr4d-bc` overlay, `libr3d`, `libr3d-bc`, and every
  non-kernel change (scheduler, launch and graph chaining, step staging, KV and checkpoint code).
- Any timing. Equal code does not rule out a different clock, memory or launch behaviour.
