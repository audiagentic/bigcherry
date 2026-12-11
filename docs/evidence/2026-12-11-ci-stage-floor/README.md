# Radiance CI stage floor, cold (2026-12-11)

Source: the `.ninja_log` of each fan-out stage of `radiance-build.yml`, dispatched cold (`cold=true fan_out=true`, run 48690515418,
branch of PR #2677, which adds the artifact step). `*.ninja_log` here are those logs (start ms, end ms, output).

| stage | wall | sum of edge durations | slowest edges (start to end, s) |
|---|---:|---:|---|
| engine | 1429 s | 9407 core-s (6.6 mean parallelism) | libr4d `r4d_ds41_ggml.hip` 794 s (635 to 1428); `r4d_hc_bf16` 274; `r4d_mla_sink` 264; `r4d_selftest.cpp` 255; `r4d_gemm_iqr_p2/p3/p1` 220/207/187 |
| libr2 | 1170 s | | `r4d_ds41_ggml.hip` 998 s (172 to 1169); `r4d_moe` 219; libgeneric `gen_rows.cpp` 177 |
| libr3d-bc | 949 s | | `units/hc_pristine.hip` 941 s; `r4d_gemm_mxfp4a8_decode` 696; `hc_read.hip` 484; `fp8a8` 431; `attn` 251; `moe` 217 |
| bc-iqr | 485 s | | four `bc_iqr_gemm*.hip` at 445 to 474 s in parallel |
| libr3d, libgeneric-gfx11 | 378 s | | `r3d_rows.cpp` 146, `r3d_attn_paged_h128` 100 |
| serving, libr4d-bc, moe-remote | 566 s | | small units, at most 47 s each |

The engine stage is work-bound: 12 edges run at t=100 s, 6 from 400 s to 1000 s, 1 at 1300 s. Starting `ds41_ggml` first would save only the
last ~90 to 120 s, where about five cores idle, so a build-order change is not worth a driver step.

## Can a unit be left out? (compile architectures and reachability)

- `r4d_ds41_ggml.hip` in the engine's libr4d: one architecture (`RAD_GPU_TARGETS=gfx1201`, `--offload-arch=gfx1201`), so no architecture list to
  cut. It carries the DeepSeek IQ2 ggml rows the R9700 helper serves (RUM22). Keep.
- `r4d_ds41_ggml.hip` in libr2: one architecture (`R2_TARGETS=gfx1030`). `components/libr2/units.txt` lists it since #2235 ("native IQ2 rows through the
  libr2 component", the 6900 XT IQ2 helper the owner asked for on 2026-12-05, RUM22); it is the gfx1030 native IQ2 expert GEMM. Dropping it removes that
  capability, so it is not droppable by a list entry. `gfx11-not-built.toml` is the composition gate for libr4d units that no gfx11 plugin compiles
  (checked by `patch-compose-check` / the bump); it does not filter a build, and libr2's own filter is the positive `units.txt`.
- libr3d-bc compiles every unit for `gfx1100` only (`--offload-arch=gfx1100`), so there is no architecture waste there either. `hc_pristine.hip` is libr4d's
  whole `r4d_hc_bf16.hip` a second time through the compat header alone (the uncapped copy, entry points renamed `_p`; the 512 kernels assemble to the same
  text as libr3's), next to the register-capped `hc_read.hip`; its rows (`hc_enter`, `hc_write`, ...) are what the Qwen4 and Flash-Next gfx1100 decode graphs select.
  `r4d_gemm_mxfp4a8_{decode,gemv,tiled}` are the rows the 27B TP3 q4bc, q6 and q6bc configurations select (`docs/evidence/2026-12-08-rcs29-wfmt-rows`).
  Both are reached by shipped configurations; the cost is the units' own size (512 kernels, template-heavy), not a list.

Remaining levers (not done, platform or source decisions): larger runners (the engine stage is core-bound), splitting a very large unit into several translation
units (a source change per unit; the rewrite step would have to carve the upstream file), or a ccache hit rate that survives a pin bump for these units (their
text changes with the pin, so they are the ones that miss).
