# libr2d

Build upstream's pinned RDNA2 library directly for gfx1030, which the stock
gfx1201 engine build skips. The release includes `kernels/libr2d.so` through
its existing kernel-library membership. No shipped configuration selects it.

The existing `libr2_generic.so` provides gfx1030 generic kernels; D2-4 moves
its build out of libr2 when that component retires.
