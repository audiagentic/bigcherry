# libr3d-bc

## Summary

BigCherry's RDNA3 (gfx1100) IQ8R tiled override library. To preserve
decode performance, configure `server.kernels` in the order
`libr3d-bc`, `libr3`, then `libr3d` (if included). Upstream source
is compiled unchanged, never copied or patched into this component.

## Outcome

One `gemm_nt_q` IQ8R row, `gemm_nt_q_iq8r_halo_tiled_bc`, is **registered**
for `M >= 65`. This is a card-free build/ABI/constraint result, **not yet
engine-qualified**: correctness, actual band selection, stored IQ8R bytes,
serving performance and precedence still need testing on the gfx1100 card.

## Detail

The native `libr3d/r3dh_gemm_i8a8.hip` is included unchanged by
`launcher.hip`; native `libr3d/r3dh_i8_layout.cpp` is included unchanged by
`layout.cpp`. The row uses the native tiled launch, group-256 layout and
relayout hooks, stored-weight encoding checks, and launch behavior. All
constraints except the measured M threshold are inherited from upstream's
`halo_iq8r_tiled_constraints`: `dtype=i8a8h`, `group=256`, `K>=256`,
`K%256=0`, `N>=128`, `N%128=0`.

The `M >= 65` bound comes from **docs/evidence tile bench libr3 vs libr3d**:
the native tiled row outperforms libr3 for wide prefill, whereas native
libr3d IQ8R rows are slower for some M=2..16 and M=17..64 shapes. Radiance
resolves rows in M bands at plan time: our row is absent from the band
ending at 64, allowing the configured `libr3` fallback to serve it.
The higher native-relative row priority is deliberate, though cross-library
precedence is controlled by library order, not priority. Listing `libr3d`
ahead of `libr3` would still make upstream's unconstrained IQ8R row
win below M=65.

The only exported dynamic symbols are the standard `rad_plugin_*` and
`rad_kernel_*` ABI entry points. The upstream `r3dh_*` functions and
layout hooks are hidden by the link version script.

## Remaining qualification (requires gfx1100)

Verify `M=64` goes to `libr3` and `M=65` goes to `libr3d-bc` with
the library order above. Compare IQ8R layout and numerical hashes against
the engine reference across representative N/K, split_n and TP ranks;
then validate cold/warm latency, throughput and mixed decode/prefill.
Until then this row must not be reported as engine-qualified.
