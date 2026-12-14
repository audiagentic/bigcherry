# libr2d

## Summary

Builds upstream Radiance's RDNA2 kernel library unchanged for gfx1030, alongside the shared generic kernels needed by the helper.

## Outcome

The release contains `kernels/libr2d.so` and `kernels/libgeneric_gfx1030.so`. No shipped configuration selects `libr2d` as its primary kernel library; the gfx1030 helper selects BigCherry's `libr2d-bc` first.

## Detail

The stock gfx1201 engine build skips upstream's RDNA2 kernel library, so this component builds it separately from the pinned Radiance source. The shared `libgeneric_gfx1030.so` is built through `../libgeneric-gfx11/bc_generic.cmake`. `libr2d` imports that generic library through its marker, and the helper's registry orders it after the last importing library.

The RDNA2 helper lists `libr2d-bc.so` before `libr2d.so` in `archs.yaml`, allowing the upstream library to provide fallback rows. The upstream pin and build inputs are declared in [component.toml](component.toml).
