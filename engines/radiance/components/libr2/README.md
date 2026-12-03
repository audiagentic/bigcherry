# libr2

## Summary

A subset of Radiance device kernels adapted for RDNA2, built against the
pinned engine sources. It currently supplies expert computation and
activation quantisation for the remote-MoE worker; it is not a complete
replacement for Radiance's upstream kernel library.

## Outcome

Limited to the rows listed in `units.txt`. Unsupported integer-matrix and
attention units are omitted. Each added row requires a successful build and
comparison against the host reference. The standalone W4 host contract test
below covers the prefill pilot; it does not qualify device rows.

## Detail

The `r3_mma16.h` compatibility tile uses shared-memory permutation and
FP32 operations where RDNA2 lacks WMMA. `r2_registry.cpp` registers only
built rows. `rewrites.txt` adapts the store-wait instruction. The block rule in
`native/r4d_moe.hip.rw` omits integer WMMA entry points from the shared MoE unit, preserving the
E4M3 activation forms used by the helper. The build
reuses the shared rewriter and compatibility headers from `../libr3`.

The [remote-MoE component](../moe-remote/README.md) is its main consumer.
See `docs/planning/active/patching-radiance-rdna3/RAD23.md` and RCS07
for design and qualification history; [component.toml](component.toml)
declares the build outputs.

## W4 prefill host contract test

Configure against a matched Radiance SDK and source tree (the existing component
configuration requires HIP source metadata), then build only the host target:

```sh
ROCR_VISIBLE_DEVICES=99 HIP_VISIBLE_DEVICES=99 nice -n 15 cmake \
  -S engines/radiance/components/libr2 -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DRADIANCE_SRC="$RADIANCE_SRC" \
  -DCMAKE_PREFIX_PATH="$RADIANCE_SDK;$ROCM_PATH" -DR2_TARGETS=gfx1030
ROCR_VISIBLE_DEVICES=99 nice -n 15 cmake --build "$BUILD_DIR" \
  --target r2_w4_rows_contract_test -j4
ROCR_VISIBLE_DEVICES=99 nice -n 15 ctest --test-dir "$BUILD_DIR" \
  -R '^r2_w4_rows_contract$' --output-on-failure
```

Set the variables to your matched SDK, source, ROCm installation and task build
directory. The component runner uses the alias target `r2_w4_rows_contract`,
which builds the same executable and matches the CTest registration.

This CPU-only test checks parameter presence/type/refusal boundaries, schema
positions, structural live tensor bounds and strides, checked arithmetic, GU/DN
part mapping and measured crossover decisions. Named parameter cases isolate
zero and negative divisible dimensions from divisibility failures. It registers
no production row and enqueues no device work. It does not establish encoded
weight correctness, pointer-table device readiness, numerical/device correctness,
end-to-end tail gather behavior, production selection or performance.
