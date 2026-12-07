# libgeneric-gfx11

## Summary

Upstream's shared kernels (libgeneric) built unchanged for gfx1100 as `libr3_generic.so`, the generic fallback listed behind
`libr3` and `libr3d-bc` for every row no BigCherry library declares.

## Outcome

Split out of libr3 (RCS29 S02) so the fallback survives libr3's retirement. Plugin name, file name and exported symbols are
unchanged, so no config, kernels list or bundle entry changes. libr2 reuses `bc_generic.cmake` for its gfx1030 build.

## Detail

`CMakeLists.txt` includes `bc_generic.cmake` (`bc_add_generic`), which adds upstream's `libgeneric` directory for `R3_TARGETS`
and renames the plugin through `bc_generic_info.cpp`.
