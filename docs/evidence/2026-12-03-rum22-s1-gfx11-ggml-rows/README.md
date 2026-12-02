# RUM22 S1: the gfx11 ggml expert and scored-router rows are compiled in and correct on a 7900 XTX

2026-12-03, one short `gpu` lease on one 7900 XTX (gfx1100), no model, no engine, production stopped for the window. Plugin: libr3 built from origin/main `1cdbaf3fd` plus only the two CMake files of #2084 (tree `af978fb4acaab3164196f44bfadadf08ce23426d`), against the composed radiance source and ABI headers of the 2026-12-01 lane build (`ad666146`). Test: `tools/lab/radiance/ggml-row-check.{cpp,sh}` (#2085, commit `7becd18da`).

## Finding: the rows were compiled out of libr3

The F4 declaration receipt said gfx11 had no `moe_gemm_ggml` or `router_scored_topk` row ("libr3d has no ggml rows"). That read libr3d, upstream's own RDNA3 library. The gfx11 provider is libr3, which compiles libr4d's units for gfx1100 through `r3_compat.h`:

- libr3 already built the ggml device units (`r4d_ds41_ggml`, `r4d_ggml_wmma`, `r4d_ds41_ggml_mr`; group `gemm_quant`, not in `exclude.txt`). The shipped gfx1100 plugin contains their kernels (the `gg_*` and `iq2w_*` symbols).
- The shipped plugin had no ggml row names: `moe_gemm_ggml_qk256` 0 hits, against 4 in libr4d.so. The rows sit under `#if defined(R4D_HAVE_GGML)` in `r4d_ds41_ggml.inc`.
- libr4d appends the ggml layout and libquant sources to `R4D_DECLARATION` and defines `R4D_HAVE_GGML` in later blocks of its CMakeLists. libr3's `r4d_declaration.cmake` read only the first `set(R4D_DECLARATION ...)` block by regex, so neither the sources nor the definition reached libr3; the lane build's `build.ninja` has no `R4D_HAVE_GGML` at all.
- Confirmed configure-only (host declaration unit `r4d_rows.cpp.o`): `moe_gemm_ggml_qk256_gemv/_tiled` 0/0 before, 2/2 after; `gemm_nt_ggml_qk256` 0 to 7; `logits_gemm_ggml_qk256` 0 to 4; `embed_lookup_ggml_qk256` 0 to 2; `router_scored_topk_f32` was already present.

Fix (#2084, 27 lines, no constants): `r4d_declaration.cmake` reads libr4d's own `if(EXISTS ${R4D_GGML_DIR}/lq_ggml_planes.cpp) list(APPEND R4D_DECLARATION ...)` block (fatal if the layout source is not in it) and `CMakeLists.txt` defines `R4D_HAVE_GGML=1` and the libquant include directory when it applied.

Full no-card build (`ninja -j2 libr3`, devices masked): the registry after libr3's stub filter has 828 rows against 814 shipped; the 14 added rows are `gemm_nt_ggml`, `moe_gemm_ggml`, `logits_gemm_ggml` in qk256 and qk32 gemv/tiled forms and `embed_lookup_ggml` qk256 and qk32. The 9 stubbed symbols are IQR/vocab entry points only. libr3.so sha256 `29b10bdb06dd1b89277c266c6204935595a64ab18cb8d4e1c26e27efad0173ff`. Component tests (`r3_groups_test`, `r3_rewrite_check`, `r3_helper_config_exports`) and the Python compose/patch/tooling tests pass.

## The test (#2085) and what its independent review changed

`ggml-row-check` dlopens the plugin and launches `moe_gemm_ggml` (IQ2_XXS experts: DeepSeek gate_up 4608x5120 with token rows, down 5120x2304 with sorted rows, 384 experts, top 6, both the gemv and tiled rows, plus a small ragged-N smoke shape 200x512) and `router_scored_topk_f32` (sqrtsoftplus, 384 experts, top 6, route scale 1.5) through the plugin ABI. Inputs are seeded and every input row depends only on its own identity, so passes of different size are comparable. Judging uses bounds derived from each element's own inputs, plus exact promises:

- experts: `|y - ref| <= u16 (|ref| + g l1) + g l1` against the exact double sum of the dequantised weight times the bf16 activation (g the K-term f32 chain bound, u16 = 2^-8); no unwritten rows; a dropped slot writes zeros; three launches identical; inside the decode band (`kMdMaxT` = 288 sorted rows, read from the source) of an aligned shape, a token's rows have the same bits whatever the pass holds and equal `gemm_nt_ggml`'s rows;
- router: ids follow the long-double ranking up to the device's derived score error (settled exp/log1p then sqrt: 3u + 2^-37 relative), identical-input ties go to the lower expert exactly, NaN is never chosen, weights within the error propagated through normalisation (score in numerator and denominator).

An independent read-only review found, and the final test fixes: (1) the dropped-slot fixture dropped the last *sorted* slot, whose identity changes with pass size, so a correct kernel failed the cross-pass comparison (now a stable token/slot identity; a regression selftest with several in-band pass sizes reproduces the old failure); (2) the router error criterion measured host libm instead of the device's evaluation (now derived and propagated); (3) the family's kernel regex missed the real decode kernels `iq2w_kernel`/`iq2w_moe_kernel` (fixed and checked against a gfx1100 plugin's records: 330 expert-family and 12 router-family records); (4) invalid options gave vacuous passes or hangs (now refused, a run that checks nothing fails); (5) failure-detection evidence was weak (a low-bit flip, a high-bit flip and a 1% coefficient error are now injected through the checker and each is named by the expected check; router mutations assert the specific failure category) and a dense row's bound allows about 1.96% at K = 5120, so every fourth activation row is sparse, whose bound is a fraction of a percent; (6) the matrix gained a ragged-N smoke, 48/49 tokens that straddle the band edge, a global sampling stride and a lease deadline.

## Run

```
MODEL=<models-root>/<DeepSeek IQ2 container> B=<work-root>/<libr3 fix build> bash tools/lab/radiance/ggml-row-check.sh
```

**Which runner produced the recorded run.** The leased run recorded below was made from checkout `7becd18da`, whose runner passed the DeepSeek geometry as literals; reading it from the container with `rad-info` was added afterwards (`a4b213ea3`, merged in #2085). The checker C++ did not change in that follow-up, so the numerical result stands, but this paragraph and the command above describe the final runner, which has not been run on a card.

The geometry (gate_up 4608x5120, down 5120x2304, 384 experts, top 6, route scale 1.5) is read from the container's metadata by `rad-info`, not from literals in the runner. One per-card lease (`agent-lease acquire gpu<first gfx1100> --ttl 45m --est 25m --wait`), order enforced by the runner: rows-only gate and checker selftest (card-free); stage A (tokens 1, 2, 16, 17, 48, 49 on gate_up, down and the smoke shape; router M 1, 4, 5); stage B (tokens 129 and 2048; router M 2048); then a second process of each stage. The window took about two minutes. Run folder: `<work-root>/runs/rum22-ggml-row-check/20261203-053605`.

## Result

| Stage | Checks | Failed | Output cases | Second process |
|---|---|---|---|---|
| rows present (5 rows) | 5 | 0 | | |
| checker selftest | 31 | 0 | | |
| A | 547 | 0 | 93 | identical hashes |
| B | 8286 | 0 | 22 | identical hashes |

Every check class passed in both stages: rows written, dropped-row zero, three-launch determinism, reference bound, router rows (8192 in B), and in A the same-bits-across-passes and moe-row-equals-gemm-row promises.

### Ratio analysis: the worst |y - ref| / bound is 0.965 (A) and 0.967 (B)

Per shape, max ratio of the sampled elements (81 passes in A, 18 in B):

| Shape | gemv | tiled |
|---|---|---|
| gate_up (K 5120) | 0.852 (min 0.29) | 0.896 |
| down (K 2304) | 0.923 | 0.936 |
| smoke (K 512, N 200) | 0.965 | 0.967 |

What this means, stated plainly. The ratio is the actual error over a worst-case bound whose dominant term is the bf16 output rounding, `u16 |ref|` (half an ulp over the value), not the accumulation. A correctly rounded bf16 result of an exact value has error U/(1+f) of that term (U uniform in 0..1, f the mantissa fraction), so the maximum over a few thousand elements sits just under 1 for a perfect kernel. A simulation of pure round-to-nearest of exact values (no accumulation error at all) gives a maximum ratio between 0.96 and 0.996 over 3,400 to 9,200 elements (median 0.98 to 0.99); the observed 0.936 to 0.967 lie at or below that. The highest ratios come where the accumulation term is a small part of the bound (the K = 512 smoke shape, and sparse rows), and the lowest (gate_up, 0.29) where the dense K = 5120 bound is wide. So about 3% margin to 1 is the metric's design, not evidence that the f32 chain bound is nearly used up, and the data give no sign of fp16 intermediates or a WMMA accumulation defect (either would be expected to push ratios above 1 on the sparse rows, where the bound leaves little slack beyond rounding; that is an expectation, not a measurement).

What the data cannot say: the output is bf16, so accumulation error finer than the bound cannot be separated from output rounding. A diagnostic that reports `got` against the bf16 rounding of the exact value in ulps (expected: equal except near a rounding boundary) would isolate it; it is not implemented (open item).

## Proved

- The libr3 gfx1100 plugin built with #2084 declares and serves the 14 ggml rows; before it, none.
- On a gfx1100 card, `moe_gemm_ggml` over IQ2_XXS experts (both gemv and tiled rows; DeepSeek gate_up and down shapes, tokens 1 to 2048, with a dropped slot and with every token sharing one expert) and `router_scored_topk` (sqrtsoftplus, 384 experts, top 6; M up to 2048; ties, NaN, -inf, very negative and above-threshold logits) agree with libref's definition (exact-double reference for the experts, long-double ranking and weights for the router) within the derived bounds on the sampled elements: 0 failures in 8,833 checks.
- The exact promises held: no unwritten rows, dropped slots zero, three launches identical, decode-band rows the same bits at every pass size and equal to `gemm_nt_ggml`'s rows (aligned shapes, tokens 1 to 49).
- Repeatable: a second process gave identical output hashes for all 115 cases.

## Not proved

- Production serving: no engine, model, manifest or weights were involved; the plane-layout / relayout / pointer-table path is not exercised (the test launches stacked native blocks).
- DeepSeek model quality or any end-to-end output.
- Performance: nothing was timed.
- libr4d / gfx1201: unchanged by the fix and not rebuilt; no R9700 comparison was run (bitwise cross-arch equality is not required and not known).
- The plugin is built against the 2026-12-01 composed source, not the latest release's; the full lane build was not run.
- Sampled, not exhaustive: 64 rows by 64 columns per pass plus sparse rows; ties between different inputs that round to the same f32 router rank are not observable.
- Helper path (RUM22 S2), F4 TP2 declarations, and the iq2 helper through the native shared path.

## Open items

- Ship #2084 and #2085; the plugin of the window is not a release asset until a release builds it.
- Ulp-distance diagnostic against the bf16 rounding of the exact value (isolates accumulation error).
- Cross-arch run of the same cases on libr4d (R9700) as information.
- Correct the F4 receipt's gfx11 line (cause: rows compiled out, not absent kernels).
- Plane-layout / relayout / table-form coverage; engine-level DeepSeek start on gfx11 (RUM22 S2).
