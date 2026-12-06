# libr3d-bc

## Summary

BigCherry's RDNA3 override library for a narrow-K IQ8R row, listed ahead of `libr3d` in `--kernels`; Radiance's own
library serves every other row (RUM32). Upstream source is included unchanged from the Radiance tree the component is
built against and is never copied or rewritten.

## Outcome

Skeleton only: the library registers zero kernel rows, so naming it ahead of `libr3d` changes nothing yet. Stage 2 adds
the row and qualifies bytes and timing on the target card.

## Detail

BigCherry-owned RDNA3 plugin library for a future *narrow-K* IQ8R override.
The native `libr3d/r3dh_gemm_i8a8.hip` is included unchanged from
`RADIANCE_SRC` in `launcher.hip`; the native
`libr3d/r3dh_i8_layout.cpp` is compiled unchanged through `layout.cpp`.
No native library is patched or copied into this component.

The library currently advertises **zero kernel rows**, so naming
`libr3d-bc` ahead of `libr3d` in a native serving config's
`server.kernels` is safe but has no effect on kernel selection. The only
dynamic public symbols are the standard `rad_plugin_*` and `rad_kernel_*`
entry points (plus toolchain-generated HIP bookkeeping symbols); upstream
`r3dh_*` functions and layout hooks have hidden visibility.

Stage 2 must add a constrained IQ8R `gemm_nt_q` row with a new launcher
that selects the narrow-K geometry from the native template, reuse the
existing native group-256 validation, layout and relayout hooks and
`split_n`/chain semantics, prove loader precedence over `libr3d`, and
qualify bytes and timing on the target card. No row is enabled before those
checks.
